"""
Tutorial 017: Data Synchronization
Demonstrates how to bundle multiple disparate streams (e.g. Det and Seg) by timestamp using the Synchronized clock.
"""

import time
from dataclasses import field as dc_field, fields

from retriever.flow import Flow, Rate, Pipeline, io
from retriever.flow.adapter import Exact
from retriever.flow.clock import Synchronized

# --- Data Definitions ---

@io
class Detection:
    label: str
    box: list[int]
    timestamp: float

@io
class Segmentation:
    mask_rle: str
    timestamp: float

@io
class SyncInput:
    # Flattened input to avoid nesting complexity in graph ports
    det_label: str = ""
    det_box: list[int] = dc_field(default_factory=lambda: [0, 0, 0, 0])
    det_timestamp: float = 0.0
    
    seg_mask_rle: str = ""
    seg_timestamp: float = 0.0

# --- Sources ---

@io
class Frame:
    id: int
    timestamp: float

class Camera(Flow[None, Frame]):
    def reset(self):
        self.idx = 0
    def step(self, _):
        self.idx += 1
        now = time.time()
        return Frame(self.idx, now)

class Detector(Flow[Frame, Detection]):
    def step(self, frame: Frame):
        # Fast processing
        return Detection(f"obj_{frame.id}", [0,0,0,0], timestamp=frame.timestamp)

class Segmenter(Flow[Frame, Segmentation]):
    def step(self, frame: Frame):
        # Slow processing delay
        time.sleep(0.05) 
        return Segmentation(f"mask_{frame.id}", timestamp=frame.timestamp)

# --- The Synchronized Bundler ---

# The clock of this node matches the timestamps, so the node keeps no buffers.
# We just define the output bundling node.

@io
class NativeResult:
    det: Detection
    seg: Segmentation
    # The runtime stamps every output field with this value, so the pair can be
    # synchronized again downstream.
    timestamp: float

class SyncBundler(Flow[SyncInput, NativeResult]):
    """
    Receives synchronized inputs and bundles them.
    The Synchronized clock runs step() only when all input fields have the same
    timestamp, and Exact reads the records of that timestamp.
    """
    def step(self, input: SyncInput) -> NativeResult:
        # Rebuild the two messages from the flattened input.
        det = Detection(input.det_label, input.det_box, input.det_timestamp)
        seg = Segmentation(input.seg_mask_rle, input.seg_timestamp)
        return NativeResult(det, seg, input.det_timestamp)

# --- Pipeline ---

def main():
    pipe = Pipeline("sync_demo")
    
    # Every node after the camera needs fields that belong together:
    # 1. Use Synchronized Clock -> Runs only when the timestamps match
    # 2. Use Exact Adapter -> Ensures we pull the matching sample
    #
    # Each field travels on its own channel, so name all fields in the clock.
    # A timestamp can arrive before the label that belongs to it.
    # Trigger does not fit here: it runs on any arrival, at the arrival time,
    # and Exact finds no record with that time.
    with pipe:
        # Camera runs at 2Hz
        cam = Camera() @ Rate(2)
        
        det_node = Detector() @ Synchronized("id", "timestamp")
        seg_node = Segmenter() @ Synchronized("id", "timestamp")
        
        sync_node = SyncBundler() @ Synchronized(
            "det_label", "det_box", "det_timestamp", "seg_mask_rle", "seg_timestamp"
        )
        
        # Fan out
        pipe.connect(cam, det_node, sync=Exact())
        pipe.connect(cam, seg_node, sync=Exact())
        
        # Fan in
        def get_map(cls, prefix):
            return {f.name: f"{prefix}_{f.name}" for f in fields(cls)}

        pipe.connect(det_node, sync_node, map=get_map(Detection, "det"), sync=Exact())
        pipe.connect(seg_node, sync_node, map=get_map(Segmentation, "seg"), sync=Exact())
        
        # Sink
        sink = Printer() @ Synchronized("det", "seg", "timestamp")
        pipe.connect(sync_node, sink, sync=Exact())
        
    print("Running Native Sync Demo...")
    pipe.run(backend="multiprocessing", duration=3.0)

class Printer(Flow[NativeResult, None]):
    def step(self, res: NativeResult):
        print(
            f"[Native] Bundled! det={res.det.label} @ {res.det.timestamp:.6f} "
            f"seg={res.seg.mask_rle} @ {res.seg.timestamp:.6f}",
            flush=True,
        )

if __name__ == "__main__":
    main()
