"""Log lines -> log keys (templates) with Drain (He et al., 2017), as LogBERT does."""
from drain3 import TemplateMiner
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig

# ids and numbers vary per line but don't change what happened; mask them before Drain sees them
MASKS = [
    (r"blk_-?\d+", "BLK"),
    (r"(\d{1,3}\.){3}\d{1,3}(:\d+)?", "IP"),
    (r"0x[0-9a-fA-F]+", "HEX"),
    (r"(?<![A-Za-z_])-?\d+(\.\d+)?(?![A-Za-z_])", "NUM"),
]


def miner(depth: int = 4, similarity: float = 0.5) -> TemplateMiner:
    config = TemplateMinerConfig()
    config.drain_depth = depth
    config.drain_sim_th = similarity
    config.masking_instructions = [MaskingInstruction(p, name) for p, name in MASKS]
    config.profiling_enabled = False
    return TemplateMiner(config=config)
