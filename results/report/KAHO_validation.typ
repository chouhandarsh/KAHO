#let navy=rgb("#153148")
#let teal=rgb("#006e68")
#let slate=rgb("#415969")
#let pale=rgb("#e8f4f2")
#set document(title:"KAHO | Building detector handoff on Hurricane Florence imagery")
#set page(paper:"a4",margin:(x:19mm,top:20mm,bottom:19mm),
 header:context [#text(size:8.5pt,weight:"bold",fill:teal)[KAHO   /   EXPERIMENTAL VALIDATION] #h(1fr) #text(size:8.5pt,fill:slate)[BUILDING DETECTION     •     xBD]],
 footer:context [#line(length:100%,stroke:0.45pt+rgb("#a7bfbe")) #v(3pt)
 #text(size:8pt,fill:slate)[Southern California → Hurricane Florence   /   Single-event pilot] #h(1fr) #text(size:8pt,fill:navy)[#counter(page).display("01 / 01",both:true)]])
#set text(font:"Libertinus Serif",size:11pt,fill:navy,lang:"en")
#set par(leading:.6em,spacing:10pt)
#let sans="Calibri"
#let title(t)=block(below:11pt)[#text(font:sans,size:21pt,weight:"bold",fill:navy)[#t]]
#let sub(t)=block(above:12pt,below:5pt)[#text(font:sans,size:11pt,weight:"bold",fill:teal)[#t]]
#let note(t)=block(width:100%,inset:10pt,fill:pale,stroke:(left:2pt+teal))[#t]
#let cap(t)=block(above:4pt,below:7pt)[#text(size:9.4pt,fill:slate)[#t]]
#let fig(name,w)=align(center,image("figures/"+name+".pdf",width:w))
#let tables=json("tables.json")
#let data(key)={
 let d=tables.at(key)
 set text(font:sans,size:9.2pt)
 table(columns:(1.45fr, ..(1fr,)*(d.header.len()-1)),align:(x,y)=>if x==0 {left} else {right},
 stroke:none,inset:(x:4pt,y:4.5pt), fill:(x,y)=>if y==0 {navy} else if calc.odd(y) {rgb("#eff4f6")} else {white},
 ..d.header.map(v=>text(fill:white,weight:"bold",v)),..d.body.flatten())
}
#show link: set text(fill:teal)
#title[Can a reserve detector retain what the active detector learned?]
#text(font:sans,size:11pt,fill:teal)[Knowledge-Aware Handoff Optimization for UAV flood surveys]

A reserve detector reproduced all *7,813 donor detections* on held-out Hurricane Florence imagery after receiving a 137,825-byte adapter package. Its building AP50–95 rose from 19.74% to 20.58%. The complete adapted inference state was 325.58 times the package size. Both models already had the same California-trained YOLOv8s detector.

#sub[Three questions, three comparisons]
*Did adaptation help?* We compared the source detector with a donor adapted on disjoint unlabeled Florence images. The mean gain was 0.844 percentage points (pp) at AP50–95. Recall rose 2.42 pp while precision fell 1.37 pp at the fixed operating threshold.

*Did the handoff preserve the gain?* A separately initialized reserve loaded only the package. Its immediate predictions matched the donor’s coordinates, classes and scores exactly for each of three adaptation orders. The reserve took no local gradient steps before this comparison.

*Did the gain persist?* On a separate 12-image stream, KAHO beat conventional replacement by 0.182 pp in pooled AP50–95. The difference reversed in the final four images. Neither strategy detected a building at the operating threshold in the first four images.
#fig("gain",95%)
#cap[Figure 1. Paired donor-minus-source gains on 94 held-out tiles. Intervals resample spatial groups and adaptation orders within this event. Page 4 details the estimator.]
#note[*Verdict on H1. The donor-ranking hypothesis remains untested.* The pilot measures handoff fidelity for one known donor. It does not establish that compatibility predicts transfer gain, identifies the best donor or separates helpful from harmful transfers.]
#sub[Scope of inference]
The detector runs on satellite imagery in a simulated replacement experiment. All three detectors run on one laptop GPU. The evidence concerns detection and serialized state on this setup. A live radio link, aircraft energy budget and real UAV imagery remain outside the experiment.

#pagebreak()
#title[Data, separation and the source detector]
The pilot repurposes the labeled xView2 Challenge test archive for an independent experiment with xBD building polygons [1]. The inventory contains 933 pre/post pairs across ten events. The pilot retains 307 Southern California fire parents and 102 Hurricane Florence flooding parents from one acquisition per event. Six Florence parents from another acquisition remain reserved. No published benchmark comparison is implied.

#data("splits")
#cap[Table 1. TRAIN and SOURCE_VAL are California partitions. All remaining rows are Florence. Groups are connected components of intersecting pre/post geographic envelopes. VAL remained unused for tuning. DESC_B serves the separate descriptor comparison only.]

We assign whole groups before splitting each post-disaster parent into four native 512 × 512 RGB tiles. File, pixel and footprint checks guard against cross-role reuse. The first tile audit caught duplicate black quadrants. A uniform exclusion removed 22 all-zero tiles without reassigning parents. Spatial proximity can still induce correlations.

Each labeled polygon is intersected with the tile before boxing. Fragments under two pixels on either side are dropped. Background tiles remain. The resulting 5,358 boxes include clipped fragments of damaged structures. One building can generate multiple boxes. No mask-derived labels enter this study.

#sub[Source training]
The VisDrone checkpoint [3] has no building class. We replace its three classification outputs, freeze backbone layers 0–9 and train the neck and head with AdamW (peak learning rate 0.0005, batch eight, seed 1729). Training includes 702 empty tiles, random flips and brightness changes. The maximum California validation AP50–95 selected epoch 6 of 14. It scored 61.70% AP50 and 28.52% AP50–95. Reloading reproduced all 180 validation prediction arrays.

#sub[What the preliminary similarity result measures]
With the adapters bypassed, we concatenate pooled 128-, 256- and 512-channel backbone outputs, averaging quadrants per original. For two sets, let $mu,nu$ denote means and $v,w$ the population variances floored at $10^(-6)$. The manuscript’s diagonal Gaussian distance and compatibility are
$ D = 1/4 sum_(j=1)^896 (v_j/w_j + w_j/v_j - 2 + (mu_j - nu_j)^2 (1/v_j + 1/w_j)), quad K = exp(-D/896). $
Two disjoint California groups of 150 scored 0.974. Against 32 Florence images they scored 0.342 and 0.309. With 32 per arm the mean within-event score was 0.870 versus 0.295 across events. The paired gap was 0.575 (conditional 95% interval 0.390–0.654, 2,000 resamples). The same Florence set was reused. Sensor, illumination and event differ together. No AP gain entered this calculation.

#pagebreak()
#title[How the donor acquired its adapter]
#sub[Detector and trainable state]
We ported the adaptation approach of Yoo et al. [2] to YOLOv8s. At backbone outputs 4, 6 and 9, the transformed feature is $z + W_2 "ReLU"(W_1 z + b_1) + b_2$. Each 1 × 1 convolution pair uses 16 bottleneck channels. Zero output weights and biases preserved the initial predictions on all 96 adaptation tiles. Only 29,616 adapter parameters received updates. The source detector and normalization buffers stayed frozen.

#sub[Alignment and selective updates]
Each step processes one parent. California training provides 1,030 feature samples per scale and 1,029 predicted object regions. For each feature type, let $m_s$ and $S_s$ denote the source mean and sample covariance. With $m_0=m_s$, the incoming batch mean $bar(f)_t$ updates a detached running history. The equal-covariance Gaussian loss is
$ m_t = (1-rho)m_(t-1)+rho bar(f)_t, quad rho=4/128, $
$ L_t = 1/2 (m_t-m_s)^T (S_s + lambda I)^(-1)(m_t-m_s), quad lambda=max(S_s)/30. $
We sum the three image losses. YOLO lacks a region head, so we average stride-eight features inside predicted boxes at confidence 0.50 after suppression. No regions means no object update. The single-class frequency factor makes the object term $10^(-4) L_"obj"$. Its summed contribution was below 0.0003% of image loss in each run.

SGD runs if the image loss exceeds $2.2 times 0.84585$ (the scaled source reference) or if the loss divided by the previous loss EMA plus $10^(-7)$ exceeds 1.05. The EMA starts at zero with decay 0.99. SGD uses learning rate 0.001, momentum 0.9 and a gradient norm cap of 1.
#data("adaptation")
#cap[Table 2. Empty steps have no qualifying object region. Frozen replay updates the means in the same order with fixed detector weights. The final loss precedes update 24.]
#fig("alignment",92%)
#cap[Figure 2. Discrepancy rose even with frozen features as the target means moved away from their initial source values. The moving trigger fired and gradients clipped on all 72 steps. There was no measured saving from update selection.]

#pagebreak()
#title[Immediate handoff on held-out imagery]
Each order starts three independent copies of the shared building detector. A stays fixed. B replays 24 unlabeled parent updates. C is evaluated before and immediately after loading B’s step-24 package. Seeds 1729, 2718 and 31415 permute the same adaptation set. No target labels or test-time updates enter the four evaluation passes. The reserve never loads the full adapted model.
#data("handoff")
#cap[Table 3. Held-out Florence TEST results in percent, averaged across three donor orders. There is one class, so building AP equals mAP. All four conditions use the same 331 labels on 94 tiles.]

#sub[Scoring and uncertainty]
COCO evaluation ranks detections above 0.001, with non-maximum suppression at IoU 0.70 and at most 100 detections per tile. AP50–95 averages ten IoU thresholds from 0.50 to 0.95. Precision and recall use confidence 0.25 and IoU 0.50. The donor averaged 82 matched and 24 false-positive boxes, versus 74 and 20 for the source. It still missed 249 boxes on average.

For a metric $M$ expressed as a fraction, adaptation gain is $100(M_B-M_A)$ pp. Reserve gain uses $100(M_(C,+)-M_(C,-))$ pp. Reconstruction error uses $100 abs(M_B-M_(C,+))$ pp. For both AP metrics, the first two estimates agreed for every seed. The last was zero throughout.
#data("gains")
#cap[Table 4. Paired AP gains in percentage points. Each bootstrap replicate resamples 23 geographic groups and three order seeds with replacement, recomputes pooled AP for each arm and averages paired gains. The 2,000-replicate percentile intervals omit uncertainty from new events, adaptation samples and source retraining.]

#fig("accuracy",78%)
#sub[What crossed the handoff boundary]
At steps 8, 16 and 24, we saved the 12 adapter tensors, timestamp, source and configuration identifiers, provenance and a frozen-feature descriptor of the latest eight updated originals. It contains 896 means and 896 population variances. The envelope carries an eight-byte length and a SHA-256 digest. The recipient resets optimizer and alignment history. Source statistics are already shared.

#note[*Integrity result.* The nine payloads passed strict state checks. On TEST, the three donor runs yielded 2,617, 2,615 and 2,581 post-suppression detections. C reproduced every array exactly. Checks included independent storage, shapes, dtypes, all 355 base state entries, 171 named buffers and decode grids. Buffers overlap the state count. No missing or unexpected keys were accepted.]

#pagebreak()
#title[Replacement during a continuing survey]
The reserved STREAM set consists of 12 Florence parents in manifest order. Each strategy predicts the entire parent before updating on its pixels. Conventional replacement starts from the source. KAHO restores only the donor package. Both reset the optimizer and alignment history. The uninterrupted reference retains both. We pool all predictions in a window before calculating AP, then average over donor orders.
#data("stream")
#cap[Table 5. Scores in percent over 46 tiles and 299 boxes. At confidence 0.25, conventional replacement matched 72 boxes, KAHO matched 76 and uninterrupted adaptation averaged 79. KAHO still missed 223 boxes.]
#fig("cumulative",88%)
#cap[Figure 3. Cumulative metrics include all images up to each step. The lower panels subtract each comparator from KAHO. Shading spans the three observed order seeds. The same stream was reused, so these ranges do not measure uncertainty across flights.]
#data("windows")
#cap[Table 6. AP50–95 (%) for overlapping reporting windows. The final four parents slightly favored conventional replacement. Pooled KAHO gains were 1.018 pp at AP50 and 0.182 pp at AP50–95.]
*Operating threshold.* All first-parent KAHO predictions matched uninterrupted adaptation. However, the highest score was only 0.0264 across strategies and orders. No strategy detected any of the first 24 boxes at 0.25. Precision there is undefined. Parent 5 alone contains 87 labels, so changes in the curve cannot isolate recovery speed.

#pagebreak()
#title[Transfer cost and limits of the evidence]
The measured package occupied *137,825 bytes*. The complete adapted inference state occupied *44,872,481 bytes*, excluding optimizer history. A reserve with the shared source already installed therefore needs 99.69% fewer bytes for this transfer. The size ratio compares the two serialized artifacts. Conventional replacement can start from a resident source without receiving either artifact.
#data("timing")
#cap[Table 7. Wall-clock milliseconds with CUDA synchronization. Each seed contributed ten measured cycles after one warm-up on an RTX 5050 Laptop GPU. Combined time sums the three package operations within each trial. Full-state decoding ends at a CPU dictionary.]

Processing excludes disk access, source loading, alignment, descriptor extraction and network transfer. Median package processing varied across seed blocks from 5.91 to 34.56 ms. Run order and hardware conditions are confounded. Installation into the resident detector includes strict value checks.
#data("network")
#cap[Table 8. Estimated one-way transmission time in ms, computed as eight times the byte count divided by the assumed bit rate. No radio latency, retransmission or protocol overhead is included.]

#sub[Threats to validity and remaining hypothesis]
One Florence acquisition and a single simulated path cannot establish generalization across disasters, aircraft or sensors. Satellite views and clipped footprints may differ substantially from UAV observations. Every adaptation step triggered and clipped. The object loss had little weight. Longer sequences may drift, and resetting optimizer history caused the two adapted trajectories to diverge after handoff.

To test H1, reserve separate validation and test events. Calibrate the compatibility threshold only on validation targets. For each test target, compare multiple donors against the same receiver, including its own adapter. Report paired uncertainty, negative transfers and decision regret against random and feature-distance choices. The current data cannot support a threshold recommendation.

#sub[References and reproducibility]
#text(size:9.6pt)[
\[1\] Gupta et al. (2019). #link("https://arxiv.org/abs/1911.09296")[xBD: A Dataset for Assessing Building Damage from Satellite Imagery]. \
\[2\] Yoo et al. (CVPR 2024). #link("https://openaccess.thecvf.com/content/CVPR2024/papers/Yoo_What_How_and_When_Should_Object_Detectors_Update_in_Continually_CVPR_2024_paper.pdf")[What, How, and When Should Object Detectors Update in Continually Changing Test Domains?] #link("https://github.com/natureyoo/ContinualTTA_ObjectDetection")[Reference implementation]. \
\[3\] #link("https://huggingface.co/dronefreak/visdrone-yolov8s")[VisDrone YOLOv8s checkpoint]. See the repository README for provenance and unresolved xBD redistribution terms. The KAHO manuscript supplies equations K1–K7, 22, 24, 26a, 27 and 29a. \
*Audit.* Stage 9 reproduced 67 score rows from saved predictions and verified nine package digests. The accompanying archive includes measurement tables, figure files and commands. Raw images and model weights are excluded.
]
