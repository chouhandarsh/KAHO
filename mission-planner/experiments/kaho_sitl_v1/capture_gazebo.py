"""Save native Gazebo images and align them to same-clock, identity-checked odometry."""
import argparse
import bisect
import hashlib
import math
import os
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

from common import digest, save_csv, save_json


def decode_rgb(width, height, step, pixel_format, data):
    if pixel_format not in {"RGB_INT8", "BGR_INT8"} or not (0 < width <= 4096 and 0 < height <= 4096):
        raise ValueError(f"Unsupported Gazebo frame format {pixel_format} ({width}x{height})")
    if step < width*3 or len(data) != height*step:
        raise ValueError("Unexpected camera stride or truncated frame")
    rgb = np.frombuffer(data, dtype=np.uint8).reshape(height, step)[:, :width*3].reshape(height,width,3)
    return np.ascontiguousarray(rgb[:, :, ::-1] if pixel_format == "BGR_INT8" else rgb)


def align_pose(stamp, sorted_poses, pose_times, max_error_ns):
    index = bisect.bisect_left(pose_times, stamp)
    neighbors = range(max(0,index-1), min(len(sorted_poses),index+1))
    if not neighbors:
        return None
    best = min(neighbors, key=lambda i: (abs(pose_times[i]-stamp), pose_times[i]))
    return sorted_poses[best] if abs(pose_times[best]-stamp) <= max_error_ns else None


def sim_time_ns(header):
    if not header.HasField("stamp"):
        raise ValueError("Gazebo message lacks a simulation timestamp")
    sec, nsec = header.stamp.sec, header.stamp.nsec
    if sec < 0 or not 0 <= nsec < 1_000_000_000:
        raise ValueError("Invalid simulation timestamp")
    return sec*1_000_000_000+nsec


def tags(header, key):
    return [value for item in header.data if item.key == key for value in item.value]


def camera_coordinates(pose, mount_xyz, mount_rpy):
    x,y,z,w=(pose[key] for key in ("qx","qy","qz","qw"))
    rotation=np.asarray([
        [1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
        [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
        [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],
    ])
    _,pitch,yaw=mount_rpy
    optical=np.asarray([math.cos(yaw)*math.cos(pitch),math.sin(yaw)*math.cos(pitch),-math.sin(pitch)])
    center=np.asarray([pose[key] for key in ("x_m","y_m","z_m")])+rotation@np.asarray(mount_xyz)
    ray=rotation@optical
    return dict(zip(("camera_x_m","camera_y_m","camera_z_m","optical_x","optical_y","optical_z"),
                    map(float,(*center,*ray))))


def collect(options):
    from gz.msgs10.image_pb2 import Image as GzImage
    from gz.msgs10.odometry_pb2 import Odometry
    from gz.transport13 import Node

    if not os.environ.get("GZ_PARTITION") or os.environ.get("GZ_IP") != "127.0.0.1":
        raise RuntimeError("Set a private GZ_PARTITION and GZ_IP=127.0.0.1 in the simulator and recorder")
    if not 0 < options.fov_rad < math.pi:
        raise ValueError("Horizontal FOV must be given in radians")
    options.extrinsic_source = options.extrinsic_source.resolve(strict=True)
    if options.out.exists():
        raise FileExistsError(options.out)
    lock = threading.Lock()
    frames, poses, problems = [], [], {}
    counts = dict(images_seen=0, images_sampled=0, poses_seen=0)
    period = int(1e9/options.hz)

    def image_cb(msg):
        with lock:
            counts["images_seen"] += 1
            try:
                stamp = sim_time_ns(msg.header)
                frame_ids = tags(msg.header, "frame_id")
                if frame_ids and frame_ids != [options.camera_frame]:
                    raise ValueError("Unexpected image frame identity")
                if frames and stamp < frames[-1]["sim_ns"]:
                    raise ValueError("Camera clock moved backwards")
                if frames and stamp-frames[-1]["sim_ns"] < period:
                    return
                if len(frames) == options.max_frames:
                    return
                fmt = msg.DESCRIPTOR.fields_by_name["pixel_format_type"].enum_type.values_by_number[msg.pixel_format_type].name
                image = decode_rgb(msg.width, msg.height, msg.step, fmt, msg.data)
                if (msg.width,msg.height) != (options.width,options.height):
                    raise ValueError("Image dimensions differ from configured camera")
                frames.append(dict(rgb=image, sim_ns=stamp, wall_receive_ns=time.time_ns(),
                                   header_frame_id=frame_ids[0] if frame_ids else "", pixel_format=fmt))
                counts["images_sampled"] += 1
            except ValueError as exc:
                problems[str(exc)] = problems.get(str(exc),0)+1

    def pose_cb(msg):
        with lock:
            counts["poses_seen"] += 1
            try:
                if tags(msg.header,"frame_id") != [options.world_frame] or tags(msg.header,"child_frame_id") != [options.body_frame]:
                    raise ValueError("Odometry frame and aircraft IDs do not match configuration")
                stamp = sim_time_ns(msg.header)
                pos, rot = msg.pose.position, msg.pose.orientation
                position = (pos.x,pos.y,pos.z)
                rotation = (rot.x,rot.y,rot.z,rot.w)
                if not all(map(math.isfinite, (*position,*rotation))) or not math.isclose(sum(v*v for v in rotation),1,abs_tol=.002):
                    raise ValueError("Invalid world pose")
                if poses and stamp <= poses[-1]["sim_ns"]:
                    raise ValueError("Non-increasing odometry clock")
                poses.append(dict(sim_ns=stamp, wall_receive_ns=time.time_ns(), aircraft=options.aircraft,
                                  x_m=pos.x,y_m=pos.y,z_m=pos.z,qx=rot.x,qy=rot.y,qz=rot.z,qw=rot.w))
            except ValueError as exc:
                problems[str(exc)] = problems.get(str(exc),0)+1

    node = Node()
    if not node.subscribe(GzImage, options.image_topic, image_cb):
        raise RuntimeError("Could not subscribe to Gazebo Image topic")
    if not node.subscribe(Odometry, options.odom_topic, pose_cb):
        raise RuntimeError("Could not subscribe to Gazebo Odometry topic")
    start = time.monotonic()
    deadline = start+options.seconds
    while time.monotonic() < deadline:
        time.sleep(.05)
    wall = time.monotonic()-start
    with lock:
        images, states, counts, problems = frames[:], poses[:], counts.copy(), problems.copy()
    save_capture(options, images, states, counts, problems, wall)


def save_capture(options, images, states, counts, problems, wall_s):
    out = options.out
    out.mkdir(parents=True, exist_ok=False)
    stamps = [r["sim_ns"] for r in states]
    save_csv(out / "poses.csv", states, ["sim_ns","wall_receive_ns","aircraft","x_m","y_m","z_m","qx","qy","qz","qw"])
    rows = []
    delta_ns = int(options.max_lag_ms*1e6)
    for index, image in enumerate(images):
        rgb = image["rgb"]
        path = f"frame_{index:05d}.png"
        Image.fromarray(rgb).save(out / path)
        pose = align_pose(image["sim_ns"], states, stamps, delta_ns)
        geometry=camera_coordinates(pose,options.camera_xyz_m,options.camera_rpy_rad) if pose else {}
        rows.append(dict(frame=path, sha256_rgb=hashlib.sha256(rgb.tobytes()).hexdigest(),
                         aircraft=options.aircraft,camera_frame=options.camera_frame,
                         width=options.width,height=options.height,horizontal_fov_rad=options.fov_rad,
                         frame_sim_ns=image["sim_ns"],frame_wall_receive_ns=image["wall_receive_ns"],
                         image_header_identity=image["header_frame_id"], image_pixel_format=image["pixel_format"],
                         pose_sim_ns=pose["sim_ns"] if pose else None,
                         lag_ns=image["sim_ns"]-pose["sim_ns"] if pose else None, aligned=pose is not None,**geometry))
    fields = ["frame","sha256_rgb","aircraft","camera_frame","width","height","horizontal_fov_rad",
              "frame_sim_ns","frame_wall_receive_ns","image_header_identity","image_pixel_format",
              "pose_sim_ns","lag_ns","aligned","camera_x_m","camera_y_m","camera_z_m","optical_x","optical_y","optical_z"]
    save_csv(out / "frames.csv", rows, fields)
    aligned = [r for r in rows if r["aligned"]]
    position_at = {x["sim_ns"]:(x["x_m"],x["y_m"],x["z_m"]) for x in states}
    positions = [position_at[r["pose_sim_ns"]] for r in aligned]
    motion = max((math.dist(positions[0],p) for p in positions),default=0.)
    coordinates = np.asarray(options.camera_rpy_rad, dtype=float)
    info = dict(aircraft=options.aircraft,image_topic=options.image_topic,odom_topic=options.odom_topic,
                body_frame=options.body_frame,world_frame=options.world_frame,clock="Gazebo simulation time ns",
                camera_extrinsic_rpy_rad=coordinates.tolist(),camera_extrinsic_xyz_m=options.camera_xyz_m,
                camera_extrinsic_source=str(options.extrinsic_source),camera_extrinsic_sha256=digest(options.extrinsic_source),
                frames=len(rows),aligned_frames=len(aligned),alignment_limit_ms=options.max_lag_ms,
                max_abs_lag_ms=max((abs(r["lag_ns"])/1e6 for r in aligned),default=None),
                image_width=options.width,image_height=options.height,horizontal_fov_rad=options.fov_rad,
                max_displacement_from_first_m=motion,distinct_matched_rgb=len({r["sha256_rgb"] for r in aligned}),
                downward_aligned_frames=sum(r["optical_z"]<0 for r in aligned),
                observed_sim_s=(stamps[-1]-stamps[0])/1e9 if len(stamps)>1 else 0,
                wall_s=wall_s,real_time_factor=(stamps[-1]-stamps[0])/(1e9*wall_s) if len(stamps)>1 else None,
                receiver_counts=counts,invalid_messages=problems)
    save_json(out / "alignment.json",info)
    if not aligned:
        raise RuntimeError(f"No synchronized image/pose pair. See {out / 'alignment.json'}")
    print(info,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    for name in ("aircraft","image-topic","odom-topic","body-frame","camera-frame"):
        parser.add_argument(f"--{name}",required=True)
    parser.add_argument("--extrinsic-source",type=Path,required=True)
    parser.add_argument("--world-frame",default="world")
    parser.add_argument("--fov-rad",type=float,required=True)
    parser.add_argument("--camera-rpy-rad",type=float,nargs=3,required=True)
    parser.add_argument("--camera-xyz-m",type=float,nargs=3,required=True)
    parser.add_argument("--width",type=int,default=512)
    parser.add_argument("--height",type=int,default=512)
    parser.add_argument("--max-lag-ms",type=float,default=50)
    parser.add_argument("--hz",type=float,default=4)
    parser.add_argument("--seconds",type=float,default=12)
    parser.add_argument("--max-frames",type=int,default=48)
    args=parser.parse_args()
    if not (0 < args.hz <= 30 and 0 < args.seconds <= 120 and 0 < args.max_frames <= 120 and args.max_lag_ms>0):
        parser.error("Invalid bounded capture configuration")
    collect(args)
