import subprocess

from xllm_regression.io import require


def inspect_idle(physical_id: int) -> dict:
    mapping = subprocess.check_output(["npu-smi", "info", "-m"], text=True, timeout=30)
    devices = []
    for line in mapping.splitlines():
        columns = line.split()
        if len(columns) >= 5 and all(value.isdigit() for value in columns[:4]):
            devices.append(tuple(int(value) for value in columns[:4]))
    matches = [device for device in devices if device[3] == physical_id]
    require(len(matches) == 1, "Cannot map physical NPU ID")
    card_id, chip_id, logic_id, _ = matches[0]
    command = ["npu-smi", "info", "-t", "proc-mem", "-i", str(card_id), "-c", str(chip_id)]
    processes = subprocess.check_output(command, text=True, timeout=30)
    require(
        "No process in device." in processes and "Process id:" not in processes,
        f"Physical NPU {physical_id} is occupied or process state is unknown",
    )
    return {
        "physical_id": physical_id,
        "card_id": card_id,
        "chip_id": chip_id,
        "logic_id": logic_id,
        "mapping": mapping,
        "processes": processes,
    }
