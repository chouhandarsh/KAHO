"""Passively record MAVLink from the process-verified Windows ArduRover SITL."""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from common import DEFAULT_RUN, save_json


def verify_listener():
    listing = subprocess.check_output(["netstat", "-ano", "-p", "TCP"], text=True, timeout=15)
    owner = []
    for line in listing.splitlines():
        parts = line.split()
        if len(parts) == 5 and parts[0] == "TCP" and parts[1].endswith(":5762") and parts[3] == "LISTENING":
            owner.append(int(parts[4]))
    if len(set(owner)) != 1:
        raise RuntimeError("Expected one local SITL owner on TCP 5762")
    pid = owner[0]
    process = subprocess.check_output(
        ["powershell.exe", "-NoProfile", "-Command",
         f"(Get-Process -Id {pid:d} -ErrorAction Stop).ProcessName"], text=True, timeout=15).strip()
    if process.lower() != "ardurover":
        raise RuntimeError("TCP 5762 is not owned by ArduRover.exe")
    return pid


def record(destination, seconds):
    from pymavlink import mavutil

    pid = verify_listener()
    allowed = {"HEARTBEAT", "ATTITUDE", "GLOBAL_POSITION_INT", "SYSTEM_TIME", "GPS_RAW_INT", "SYS_STATUS"}
    mav = mavutil.mavlink_connection("tcp:127.0.0.1:5762", autoreconnect=False, retries=1)
    data, expected = [], None
    start = time.monotonic()
    try:
        while time.monotonic() - start < seconds:
            msg = mav.recv_match(type=list(allowed), blocking=True, timeout=1)
            if msg is None:
                continue
            src = (msg.get_srcSystem(), msg.get_srcComponent())
            if msg.get_type() == "HEARTBEAT" and msg.autopilot == mavutil.mavlink.MAV_AUTOPILOT_ARDUPILOTMEGA:
                permitted = {mavutil.mavlink.MAV_TYPE_GROUND_ROVER, mavutil.mavlink.MAV_TYPE_SURFACE_BOAT}
                if msg.type not in permitted or (expected is not None and src != expected):
                    raise RuntimeError(f"Unexpected heartbeat: source={src} vehicle_type={msg.type}")
                expected = src
            if expected is not None and src == expected:
                data.append(dict(receiver_wall_ns=time.time_ns(), receiver_monotonic_ns=time.monotonic_ns(),
                                 system_id=src[0], component_id=src[1], **msg.to_dict()))
    finally:
        mav.close()
    if not expected or verify_listener() != pid:
        raise RuntimeError("No verified local SITL heartbeat or listener changed")
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "rover_telemetry.jsonl").open("w", encoding="utf-8") as f:
        for row in data:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    counts = {key: sum(row["mavpackettype"] == key for row in data) for key in sorted(allowed)}
    info = dict(connection="tcp:127.0.0.1:5762", listener_pid=pid, expected_process="ArduRover.exe",
                system_id=expected[0], component_id=expected[1], message_counts=counts,
                wall_s=time.monotonic()-start, commands_sent=0, sensor_frames=0,
                observed_sim_armed=any(r["base_mode"] & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
                                       for r in data if r["mavpackettype"]=="HEARTBEAT"),
                classification="SITL telemetry audit")
    save_json(destination / "routing_observed.json", info)
    print(info, flush=True)


def verify_version_ack(destination, expected_system=1, expected_component=1):
    """Send one read-only AUTOPILOT_VERSION request to the verified SITL process."""
    os.environ.setdefault("MAVLINK20","1")
    from pymavlink import mavutil

    pid=verify_listener()
    client_system,client_component=246,190
    connection="tcp:127.0.0.1:5762"
    endpoint=mavutil.mavlink_connection(connection,source_system=client_system,
                                        source_component=client_component,autoreconnect=False,retries=1)
    expected=(expected_system,expected_component)
    commands=0
    outcome=dict(connection=connection,listener_pid=pid,expected_system=expected_system,
                 expected_component=expected_component,client_system=client_system,client_component=client_component)
    try:
        heartbeat=endpoint.wait_heartbeat(timeout=5)
        rover_types={mavutil.mavlink.MAV_TYPE_GROUND_ROVER,mavutil.mavlink.MAV_TYPE_SURFACE_BOAT}
        if (heartbeat is None or (heartbeat.get_srcSystem(),heartbeat.get_srcComponent())!=expected
                or heartbeat.autopilot!=mavutil.mavlink.MAV_AUTOPILOT_ARDUPILOTMEGA
                or heartbeat.type not in rover_types or verify_listener()!=pid):
            raise RuntimeError("Unverified local SITL version request target")
        start=time.monotonic()
        command=mavutil.mavlink.MAV_CMD_REQUEST_MESSAGE
        endpoint.mav.command_long_send(*expected,command,0,mavutil.mavlink.MAVLINK_MSG_ID_AUTOPILOT_VERSION,0,0,0,0,0,0)
        commands=1
        ack,version=None,None
        while time.monotonic()-start<6 and (ack is None or version is None):
            msg=endpoint.recv_match(type=["COMMAND_ACK","AUTOPILOT_VERSION"],blocking=True,timeout=1)
            if msg is None or (msg.get_srcSystem(),msg.get_srcComponent())!=expected:
                continue
            if msg.get_type()=="AUTOPILOT_VERSION":
                version=int(msg.flight_sw_version)
            elif msg.command==command:
                address=(getattr(msg,"target_system",0),getattr(msg,"target_component",0))
                if address not in {(client_system,client_component),(0,0)}:
                    continue
                ack=dict(sender_system=msg.get_srcSystem(),sender_component=msg.get_srcComponent(),
                         target_system=address[0],target_component=address[1],command=int(msg.command),
                         result=int(msg.result),wall_delay_ms=(time.monotonic()-start)*1000)
        outcome.update(ack=ack,flight_sw_version=version,commands_sent=commands)
        if ack is None or ack["result"]!=mavutil.mavlink.MAV_RESULT_ACCEPTED or version is None:
            raise RuntimeError("The local SITL did not return both an accepted version ACK and version message")
    except (OSError,RuntimeError) as exc:
        outcome.update(error=str(exc),commands_sent=commands)
        raise
    finally:
        endpoint.close()
        destination.mkdir(parents=True,exist_ok=True)
        save_json(destination/"version_request_ack.json",outcome)
    print(outcome,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--seconds", type=int, choices=range(2, 31), default=8)
    parser.add_argument("--version-ack",action="store_true")
    args = parser.parse_args()
    dest=args.run.resolve()/"sitl"
    if args.version_ack:
        verify_version_ack(dest)
    else:
        record(dest,args.seconds)
