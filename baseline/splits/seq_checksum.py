"""Order-sensitive checksum of a sequence of identifiers.

This is the Python counterpart of `pigbcart:::.seq_checksum()`. The two must
produce identical values; `inst/validation/validate_checksum.R` checks that on
a set of fixed test vectors.

WHY NOT SHA-256. Base R has no cryptographic hash. `tools::md5sum()` hashes
files, not vectors, and `digest`/`openssl` are extra dependencies that a reader
reproducing the paper should not have to install merely to confirm that their
copy of the data is the right one. A polynomial rolling hash modulo the prime
2^31 - 1 needs nothing beyond base arithmetic in either language, and it is
order-sensitive, which is the property being tested here. It is not a
cryptographic hash and is not claimed to be one: it detects a reordered,
re-filtered or different release, not a deliberately crafted collision.

WHY ORDER MATTERS. The shipped split files hold POSITIONAL indices into the
prepared frame. A frame with the same rows in a different order has the same
row count and the same identifier multiset, so a count check and an unordered
checksum both pass, and the indices then select a different set of policies.
Position enters this hash through the powers of the multiplier, so any
permutation changes the value.

Usage:
    from seq_checksum import seq_checksum
    seq_checksum(df["IDpol"])
"""

MOD = 2147483647  # 2^31 - 1, prime
MULT = 131


def seq_checksum(x) -> str:
    """Rolling hash of ``x`` as a newline-terminated byte stream.

    Every element is rendered with ``str()``, then followed by a newline, so
    that ("12", "3") and ("1", "23") differ. Returns the value as a string so
    that it round-trips through CSV without becoming a float.
    """
    h = 0
    for item in x:
        for b in str(item).encode("utf-8"):
            h = (h * MULT + b) % MOD
        h = (h * MULT + 10) % MOD  # newline
    return str(h)


if __name__ == "__main__":  # a handful of fixed vectors, shared with the R side
    VECTORS = {
        "empty": [],
        "single": ["1"],
        "digits": ["1", "2", "3"],
        "ambiguity": ["12", "3"],
        "ambiguity_b": ["1", "23"],
        "idpol_like": ["1", "3", "5", "10", "11", "13", "15", "17", "18", "21"],
        "reversed": ["21", "18", "17", "15", "13", "11", "10", "5", "3", "1"],
    }
    for name, v in VECTORS.items():
        print(f"{name},{seq_checksum(v)}")
