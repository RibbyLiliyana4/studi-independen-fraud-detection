"""Utilitas privasi & masking PII (UU PDP No. 27 Tahun 2022)."""

import hashlib
import os
from typing import Dict

DEFAULT_SALT = os.environ.get("PDP_HASH_SALT", "vinix7_uupdp_2022_salt_v1")

FIRST_NAMES = [
    "Budi", "Siti", "Agus", "Dewi", "Andi", "Rina", "Eko", "Sri",
    "Hendra", "Lestari", "Rizky", "Putri", "Dian", "Fajar", "Nadia",
    "Wahyu", "Fitri", "Bayu", "Ayu", "Reza", "Intan", "Dimas",
    "Ratna", "Arif", "Maya", "Yoga", "Tari", "Ilham", "Sari", "Bagus",
]

LAST_NAMES = [
    "Santoso", "Wijaya", "Pratama", "Kusuma", "Saputra", "Utami",
    "Hidayat", "Rahayu", "Nugroho", "Permata", "Setiawan", "Maharani",
    "Wibowo", "Puspita", "Kurniawan", "Sari", "Firmansyah", "Anggraini",
    "Ramadhan", "Kartika", "Gunawan", "Handayani", "Maulana", "Pertiwi",
    "Susanto", "Oktaviani", "Prabowo", "Mulyani", "Hakim", "Cahyani",
]


def _deterministic_int(identifier: str, salt: str = DEFAULT_SALT) -> int:
    digest = hashlib.sha256(f"{salt}:{identifier}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def generate_synthetic_name(account_id: str) -> str:
    val = _deterministic_int(str(account_id), salt="name_gen")
    first = FIRST_NAMES[val % len(FIRST_NAMES)]
    last = LAST_NAMES[(val // len(FIRST_NAMES)) % len(LAST_NAMES)]
    return f"{first} {last}"


def generate_synthetic_account(account_id: str) -> str:
    val = _deterministic_int(str(account_id), salt="acct_gen")
    # 12 digit, tidak diawali 0
    num = 100000000000 + (val % 899999999999)
    return f"{num:012d}"


def pseudonymize_sha256(value: str, salt: str = DEFAULT_SALT, length: int = 16) -> str:
    digest = hashlib.sha256(f"{salt}:{value}".encode("utf-8")).hexdigest()
    return digest[:length]


def mask_name(full_name: str) -> str:
    """Sensor nama, misal 'Budi Santoso' -> 'B*** S******'."""
    parts = str(full_name).strip().split()
    masked_parts = []
    for part in parts:
        if len(part) <= 1:
            masked_parts.append("*")
        else:
            masked_parts.append(part[0] + "*" * (len(part) - 1))
    return " ".join(masked_parts)


def mask_account_number(account_number: str, visible_last: int = 4) -> str:
    """Sensor nomor rekening, sisakan 4 digit terakhir."""
    acc = str(account_number).strip()
    if len(acc) <= visible_last:
        return "*" * len(acc)
    return "*" * (len(acc) - visible_last) + acc[-visible_last:]


def apply_uupdp_privacy(
    account_id: str,
    full_name: str = None,
    account_number: str = None,
    salt: str = DEFAULT_SALT,
) -> Dict[str, str]:
    """Generate identitas sintetis (jika kosong), pseudonym SHA-256, dan versi masked-nya."""
    raw_name = full_name if full_name else generate_synthetic_name(account_id)
    raw_acct = account_number if account_number else generate_synthetic_account(account_id)
    return {
        "raw_id": str(account_id),
        "raw_name": raw_name,
        "raw_account": raw_acct,
        "pseudonym_hash": pseudonymize_sha256(str(account_id), salt=salt),
        "masked_name": mask_name(raw_name),
        "masked_account": mask_account_number(raw_acct),
    }
