"""Industrial Fieldbus Simulator: Modbus RTU CRC-16 (0xA001), Modbus TCP FC03/FC06 & Virtual Slave."""

from __future__ import annotations
import struct
from typing import Dict, List


def modbus_crc16(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc >> 1) ^ 0xA001) if (crc & 1) else (crc >> 1)
    return crc & 0xFFFF


class VirtualModbusSlave:
    """Esclavo virtual Modbus con mapa de holding registers para pruebas sin PLC fisico."""

    def __init__(self, num_registers: int = 128, unit_id: int = 1) -> None:
        self.unit_id = unit_id
        self.registers: List[int] = [0] * num_registers

    def handle_tcp_frame(self, frame: bytes) -> bytes:
        tx_id, proto_id, _length, uid = struct.unpack(">HHHB", frame[:7])
        pdu = frame[7:]
        fc = pdu[0]
        if fc == 0x03:  # Read Holding Registers
            addr, qty = struct.unpack(">HH", pdu[1:5])
            vals = self.registers[addr: addr + qty]
            resp_pdu = struct.pack(">BB", 0x03, len(vals) * 2) + b"".join(struct.pack(">H", v & 0xFFFF) for v in vals)
        elif fc == 0x06:  # Write Single Register
            addr, val = struct.unpack(">HH", pdu[1:5])
            self.registers[addr] = val & 0xFFFF
            resp_pdu = pdu[:5]
        else:
            resp_pdu = struct.pack(">BB", fc | 0x80, 0x01)
        mbap = struct.pack(">HHHB", tx_id, proto_id, len(resp_pdu) + 1, uid)
        return mbap + resp_pdu


def build_fc03_tcp(tx_id: int, unit_id: int, start_addr: int, count: int) -> bytes:
    pdu = struct.pack(">BHH", 0x03, start_addr, count)
    return struct.pack(">HHHB", tx_id, 0, len(pdu) + 1, unit_id) + pdu


def build_fc06_tcp(tx_id: int, unit_id: int, addr: int, value: int) -> bytes:
    pdu = struct.pack(">BHH", 0x06, addr, value & 0xFFFF)
    return struct.pack(">HHHB", tx_id, 0, len(pdu) + 1, unit_id) + pdu
