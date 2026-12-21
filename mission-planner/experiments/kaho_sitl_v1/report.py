"""Generate Markdown and IEEE-compatible LaTeX from completed evidence."""
import argparse
from pathlib import Path

from common import DEFAULT_RUN, HERE, digest, read_csv, read_json, save_json
from freeze import validate_lock


def fmt(v, digits=3):
    if v in (None,""):
        return "unavailable"
    return f"{float(v):.{digits}f}"


def percent(v):
    return "undefined" if v in (None,"") else f"{100*float(v):.1f}%"


def interval(row):
    if row["lower"] in (None,"") or row["upper"] in (None,""):
        return "unavailable"
    return f"[{fmt(row['lower'])}, {fmt(row['upper'])}]"


def main(run):
    validate_lock(run)
    local_files = [p for p in HERE.iterdir() if p.suffix in {".py",".md",".json",".sdf",".xml"}
                   and p.is_file()]
    save_json(run/"code_hashes.json",{p.name:digest(p) for p in sorted(local_files)})
    folder = run/"satellite_h1"
    if not (folder/"ranking.json").is_file() and (run/"satellite_h1_exact/ranking.json").is_file():
        folder=run/"satellite_h1_exact"
    replay=folder.name
    lines = ["# KAHO validation results","",
             "## SITL and camera","","The Windows rover audit and the satellite replays are separate evidence streams.",""]
    tex = [r"\section{KAHO validation}",r"\label{sec:kaho-validation-sitl}"]
    route_path = run/"sitl/routing_observed.json"
    if route_path.is_file():
        route = read_json(route_path)
        c = route["message_counts"]
        lines += [
            f"Mission Planner and the passive receiver shared the local ArduRover process. "
            f"The receiver recorded {c['HEARTBEAT']} heartbeats, {c['ATTITUDE']} attitude packets and "
            f"{c['GLOBAL_POSITION_INT']} position packets from system {route['system_id']}, "
            f"component {route['component_id']} over TCP 5762. The audit sent {route['commands_sent']} commands.",
            "",
        ]
    ack_path=run/"sitl/version_request_ack.json"
    if ack_path.is_file():
        version=read_json(ack_path)
        if version.get("ack") and version["ack"]["result"]==0:
            ack=version["ack"]
            lines += [f"A separate read-only version request received an accepted acknowledgement from "
                      f"SITL system {ack['sender_system']}, component {ack['sender_component']}, "
                      f"addressed to requesting system {ack['target_system']}. [ACK record](sitl/version_request_ack.json)",""]
    lines += [
        "WSL returned `Wsl/E_ACCESSDENIED` in the execution environment. No running Gazebo or synchronized "
        "aircraft-camera feed was verified. Native Gazebo capture code was tested for decoding and timing "
        "arithmetic with synthetic inputs. No synchronized camera frame, flight motion check, residential-world "
        "labels, two-aircraft handoff or closed-loop mission was measured.","",
    ]
    tex.append("The Windows ArduRover run provided a local telemetry audit. "
               "A synchronized aircraft camera and closed-loop survey outcomes were unavailable.")
    dev_path=run/"detector_smoke/development.json"
    if dev_path.is_file():
        dev=read_json(dev_path)
        matches=read_csv(run/"detector_smoke/restore_checks.csv")
        lines += [
            f"The frozen building detector scored {dev['map50_95']*100:.2f}% AP50–95 on "
            f"{dev['frames']} Midwest development tiles with {dev['annotations']} xBD footprint boxes. "
            f"Independent donor and receiver instances matched {sum(int(r['exact_frames']) for r in matches)} of "
            f"{sum(int(r['frames']) for r in matches)} paired frame comparisons on the Harvey South engineering run. "
            "These are satellite inputs. The [RGB and overlay](detector_smoke/) are examples from development data.","",
        ]
    audit_path=run/"label_audit/audit.json"
    if audit_path.is_file():
        audit=read_json(audit_path)
        lines += [
            f"Reconstructed {audit['verified_boxes']:,} original footprint boxes across "
            f"{audit['verified_tiles']} tiles and reconciled their saved coordinates. "
            f"The {audit['parent_scoped_ids']:,} parent-scoped IDs identify annotation fragments within "
            "an original. A persistent identity across acquisitions was unavailable. "
            "See the [audit contact sheet](label_audit/contact_sheet.png).","",
        ]
    if (folder/"ranking.json").is_file():
        rank=read_json(folder/"ranking.json")
        main_rank=rank["primary"]
        data=read_json(folder/"audit.json")
        policies=read_csv(folder/"policy_summary.csv")
        effects=read_csv(folder/"policy_contrasts.csv")
        by={(p["receiver"],p["policy"]):p for p in policies}
        lines += [
            "## Donor ranking in the locked satellite replay","",
            f"COCO rescoring covered **{data['donor_rows']} donor comparisons** on "
            f"{data['test_tiles']} TEST tiles across six grids and {main_rank['sites']} acquisition-event blocks. "
            f"Ranking was defined in {main_rank['defined_groups']} of {main_rank['groups']} fixed comparisons.",
            "",
            f"**H1 verdict in this replay: {main_rank['verdict']}.** The equal-event mean Spearman rho was "
            f"**{fmt(main_rank['estimate'])}** with a 95% paired event-bootstrap interval "
            f"**{interval(main_rank)}** (2,000 draws). Excluding within-Harvey transfers gave "
            f"{fmt(rank['exclude_within_event']['estimate'])} {interval(rank['exclude_within_event'])}. "
            "The donor bank is fixed and shared. Five event blocks give limited uncertainty resolution. "
            "The receiver's own K is constant within each decision, so subtracting it leaves the donor ranks unchanged.",
            "",
            "## Transfer decisions","",
            "| Receiver | Policy | AP50–95 gain (pp) | Transfer rate | Harm among transfers | Harm per decision | Oracle regret (pp) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for state in ("fresh","adapted"):
            for policy in ("keep","expected_random","newest","highest_K","threshold_only",
                           "positive_DeltaK_diagnostic","oracle"):
                row=by[state,policy]
                label=policy.replace("_"," ")
                lines.append(f"| {state} | {label} | {fmt(row['gain_pp_estimate'])} | "
                             f"{percent(row['transfer_estimate'])} | {percent(row['harm_among_transfers_estimate'])} | "
                             f"{percent(row['harm_estimate'])} | {fmt(row['regret_pp_estimate'])} |")
        lines += ["","The cutoff was fixed from two validation directions. Expected random averages all external candidates. "
                  "Each rate averages events first. Harm among transfers is the ratio of event-average harm "
                  "to event-average transfer frequency. Newest uses saved package timestamps, since flight ages "
                  "were unavailable. The oracle uses future labels only for retrospective scoring.",""]
        for state in ("fresh","adapted"):
            for baseline in ("highest_K","threshold_only"):
                gain=next(r for r in effects if (r["receiver"],r["baseline"],r["measure"])==(state,baseline,"gain_pp"))
                harm=next(r for r in effects if (r["receiver"],r["baseline"],r["measure"])==(state,baseline,"harm"))
                lines.append(f"- {state.capitalize()} diagnostic versus {baseline.replace('_',' ')}: "
                             f"paired AP difference {fmt(gain['estimate'])} pp, 95% interval {interval(gain)}. "
                             f"Paired harm per decision difference {fmt(float(harm['estimate'])*100,1)} percentage points.")
        primary=[r for r in effects if r["baseline"]=="threshold_only" and r["receiver"]=="combined"]
        ap=next(r for r in primary if r["measure"]=="gain_pp")
        harm=next(r for r in primary if r["measure"]=="harm")
        if harm["upper"] and float(harm["upper"])<0:
            verdict="supported for fewer harmful decisions in the satellite replay"
        elif ap["lower"] and float(ap["lower"])>0:
            verdict="supported for higher AP in the satellite replay"
        elif (ap["upper"] and float(ap["upper"])<0) and (harm["lower"] and float(harm["lower"])>0):
            verdict="contradicted in the satellite replay"
        else:
            verdict="inconclusive in the satellite replay"
        combined_threshold=by["combined","threshold_only"]
        combined_diagnostic=by["combined","positive_DeltaK_diagnostic"]
        lines += ["",f"**Own-model decision verdict: {verdict}.** At the same cutoff, the transfer frequency went "
                  f"from {percent(combined_threshold['transfer_estimate'])} to "
                  f"{percent(combined_diagnostic['transfer_estimate'])}. Harm per decision changed by "
                  f"{fmt(100*float(harm['estimate']),1)} percentage points "
                  f"(95% interval [{fmt(100*float(harm['lower']),1)}, {fmt(100*float(harm['upper']),1)}]). "
                  f"The paired AP difference was {fmt(ap['estimate'])} pp {interval(ap)}."]
        lines += ["",f"[Measurements]({replay}/donor_matrix.csv) · [Negative transfers]({replay}/negative_transfers.csv) · "
                  f"[Scatterplot]({replay}/donor_scatter.png) · [Site estimates]({replay}/site_ranking.png) · "
                  f"[Policy gains]({replay}/policy_gains.png) · "
                  f"[Paired policy intervals]({replay}/policy_contrasts.csv)",""]
        if (folder/"selection_baselines.csv").is_file():
            lines += [f"[Secondary distance baselines and top-k tests]({replay}/selection_baselines.csv) use pair means "
                      "across the matched adaptation orders.",""]
        equivalent=run/"satellite_h1_exact/audit.json"
        if equivalent.is_file():
            scorer=read_json(equivalent)
            lines += [f"The accelerated evaluator was compared against "
                      f"{scorer['direct_coco_reference_blocks']} direct COCOeval model blocks "
                      f"with maximum absolute metric discrepancy {scorer['max_metric_difference']:.2g}. "
                      "[Scorer comparison](satellite_h1_exact/scorer_equivalence.csv)",""]
        tex.extend([
            r"\subsection{Frozen satellite donor ranking}",
            f"Across six held-out xBD grids in {main_rank['sites']} event blocks, "
            f"{main_rank['defined_groups']} of {main_rank['groups']} within-decision rank comparisons were defined. "
            f"The equal-event mean Spearman correlation was {fmt(main_rank['estimate'])} "
            f"(95\\% event-bootstrap interval {interval(main_rank)} from 2,000 draws). "
            f"The verdict for positive association in this replay was {main_rank['verdict']}. "
            "Inference conditions on the shared bank.",
            r"\subsection{Transfer decision}",
        ])
        for state in ("fresh","adapted"):
            r=by[state,"positive_DeltaK_diagnostic"]
            baseline=by[state,"highest_K"]
            tex.append(f"For {state} receivers, the diagnostic and unconditional highest-compatibility rules "
                       f"yielded {fmt(r['gain_pp_estimate'])} and {fmt(baseline['gain_pp_estimate'])} "
                       r"AP$_{50:95}$ percentage points relative to keeping the current model.")
    else:
        lines += ["Expanded satellite analysis has not completed.",""]

    historical=run/"historical_florence_reproduction/run.json"
    lines += [
        "## Historical Florence replay","",
        "The original known-donor pilot reported exact agreement on 7,813 detections and gains of 0.844 pp "
        "immediately and 0.182 pp over the subsequent stream. Those are historical reference values.","",
    ]
    if historical.is_file():
        lines += ["The current run repeated the frozen chronological protocol in a separate folder. "
                  "See [stream outputs](historical_florence_reproduction/) and its prediction-before-update logs.",""]
    replay_check=run/"historical_florence_reproduction/archive_prediction_reproduction.json"
    if replay_check.is_file():
        rows=read_json(replay_check)
        lines += [f"The rerun matched {sum(r['exact_tiles'] for r in rows)} of "
                  f"{sum(r['tiles'] for r in rows)} archived frame-level prediction arrays.",""]
    processing_path=run/"handoff_processing/summary.json"
    if processing_path.is_file():
        timing=read_json(processing_path)
        lines += [
            "## Local handoff processing","",
            f"The {timing['repeats']} warmed trials measured median serialization, verification, loading and first "
            f"prediction times of {fmt(timing['median']['serialize_ms'],2)}, {fmt(timing['median']['verify_ms'],2)}, "
            f"{fmt(timing['median']['load_ms'],2)} and {fmt(timing['median']['predict_one_frame_ms'],2)} ms. "
            f"The {fmt(timing['median']['ideal_1_mbps_ms'],2)} ms ideal link time is arithmetic on actual bytes at "
            "1 Mbps. No connection or radio delay was measured for this benchmark. [Timing plot](handoff_processing/processing.png)","",
        ]
    lines += ["## Mission benefit","",
              "**Untested.** No camera-backed closed-loop missions were run. Unique counts, coverage by deadline, "
              "reserve demand, communication timing and flight energy remain unavailable. "
              "Satellite labels are clipped footprints subject to the 100-detection cap. "
              "No online access to evaluator labels was provided.",""]
    snap_path=run/"snapshot_checks/checks.csv"
    if snap_path.is_file():
        snaps=read_csv(snap_path)
        lines += [f"Static allocation checks enumerated {len(snaps)} declared fixtures. "
                  "One explicitly competing fixture can terminate locally with a positive gap to the enumerated optimum. "
                  "The fixtures verify the objective, candidate admission and resource accounting only. "
                  "[Snapshot checks](snapshot_checks/checks.csv)",""]
    tex.append("Mission-level count error, coverage, handoff gaps and energy outcomes were unavailable.")
    (run/"RESULTS.md").write_text("\n".join(lines),encoding="utf-8")
    (run/"results.tex").write_text("\n\n".join(tex)+"\n",encoding="utf-8")
    print(run/"RESULTS.md",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=DEFAULT_RUN)
    main(parser.parse_args().run.resolve())
