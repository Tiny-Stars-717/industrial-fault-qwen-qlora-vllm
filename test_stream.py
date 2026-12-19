import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from eval.bench_vllm import measure_stream, percentile_ms


def chunk(text=None, calls=None):
    return NS(choices=[NS(delta=NS(content=text, tool_calls=calls))])


class StreamTiming(unittest.TestCase):
    def test_skips_metadata(self):
        def stream():
            yield NS(choices=[])
            yield chunk()
            yield chunk(calls=[NS(function=None)])
            clock.return_value = 3
            yield chunk("answer")
            yield chunk("end")
        with patch("time.perf_counter", return_value=1) as clock:
            self.assertEqual(measure_stream(stream(), 0), (3, 3, 2))

    def test_tool_output(self):
        tool = NS(function=NS(name="search", arguments=""))
        self.assertEqual(measure_stream([chunk(calls=[tool])], 0)[2], 1)

    def test_no_output(self):
        with self.assertRaises(ValueError):
            measure_stream([chunk()], 0)

    def test_nearest_rank(self):
        self.assertEqual(percentile_ms([0.3, 0.1, 0.2], 0.95), 300)
