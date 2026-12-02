"""salt.data — the v2 dataset pipeline: readers, processors, the
`SaltDataset` runtime and `SaltDataModule` Lightning wiring.
"""

from __future__ import annotations

from salt.data.base import Processor, Reader, RowBlock, SaltDatasetModule, WorkerCtx
from salt.data.batch_transforms import SignFlip
from salt.data.datamodule import SaltDataModule
from salt.data.dataset import MODEL_VISIBLE_NAMESPACES, SaltDataset
from salt.data.input_samples import InputSamples
from salt.data.iterable_dataset import DEFAULT_BLOCK_ROWS, IterableSaltDataset
from salt.data.manifest import CorpusManifest, ManifestEntry, build_manifest
from salt.data.processors.cut import ConstituentSelection
from salt.data.processors.features import Features
from salt.data.processors.ftag_labeller import FtagLabeller
from salt.data.processors.labels import Labels
from salt.data.processors.maskformer_targets import MaskFormerTargets
from salt.data.processors.multi_target import MultiTarget
from salt.data.readers.cuts import Cut, GlobalObjectCuts
from salt.data.readers.ftag1lite_categories import ContainerOneHot
from salt.data.readers.ftag1lite_reader import FTAG1LITEReader
from salt.data.readers.multisample_reader import MultiSampleReader, SampleConfig
from salt.data.readers.reader import GroupConfig, H5StructuredReader
from salt.data.readers.stream import StreamConfig
from salt.data.readers.uproot_reader import UprootGroupConfig, UprootReader
from salt.data.readers.xaod_reader import xAODGroupConfig, xAODReader

__all__ = [
    "DEFAULT_BLOCK_ROWS",
    "MODEL_VISIBLE_NAMESPACES",
    "ConstituentSelection",
    "ContainerOneHot",
    "CorpusManifest",
    "Cut",
    "FTAG1LITEReader",
    "Features",
    "FtagLabeller",
    "GlobalObjectCuts",
    "GroupConfig",
    "H5StructuredReader",
    "InputSamples",
    "IterableSaltDataset",
    "Labels",
    "ManifestEntry",
    "MaskFormerTargets",
    "MultiSampleReader",
    "MultiTarget",
    "Processor",
    "Reader",
    "RowBlock",
    "SaltDataModule",
    "SaltDataset",
    "SaltDatasetModule",
    "SampleConfig",
    "SignFlip",
    "StreamConfig",
    "UprootGroupConfig",
    "UprootReader",
    "WorkerCtx",
    "build_manifest",
    "xAODGroupConfig",
    "xAODReader",
]
