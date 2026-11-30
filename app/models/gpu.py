import pynvml
import structlog
import torch

from app.models.types import GpuInfo

log = structlog.stdlib.get_logger(__name__)


def probe_gpu() -> GpuInfo:
    """Blocking. Missing NVML leaves fields None; torch errors propagate and the route degrades them.

    Allocated and reserved are separate reads, so they can disagree slightly during inference.
    """
    # is_initialized, not is_available: a CPU-mode server must not create a CUDA context just to report on it.
    if not torch.cuda.is_initialized():  # type: ignore[no-untyped-call]
        return GpuInfo(torch_version=torch.__version__, cuda_version=torch.version.cuda)

    properties = torch.cuda.get_device_properties(0)
    used: int | None = None
    total: int = properties.total_memory
    utilization: float | None = None
    try:
        pynvml.nvmlInit()
        try:
            # By UUID: NVML indices ignore CUDA_VISIBLE_DEVICES, so index 0 may be another GPU.
            handle = pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{properties.uuid}")
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            used, total = int(memory.used), int(memory.total)
            utilization = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu / 100
        finally:
            pynvml.nvmlShutdown()
    except pynvml.NVMLError as exc:
        log.warning("nvml_unavailable", error=str(exc))

    return GpuInfo(
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        name=properties.name,
        torch_allocated_bytes=torch.cuda.memory_allocated(0),
        torch_reserved_bytes=torch.cuda.memory_reserved(0),
        vram_used_bytes=used,
        vram_total_bytes=total,
        utilization_ratio=utilization,
    )
