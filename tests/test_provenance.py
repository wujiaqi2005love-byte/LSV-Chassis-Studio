import unittest
from lsvchassis.data.provenance import Provenance


def test_only_physical_is_measured():
    measured = [p for p in Provenance if p.is_measured]
    assert measured == [Provenance.PHYSICAL_TEST]


class TestProvenance(unittest.TestCase):
    def test_provenance_flag(self):
        test_only_physical_is_measured()


if __name__ == "__main__":
    unittest.main()
