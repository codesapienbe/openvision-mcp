from app.services.stats_service import StatsService


def test_stats_increment_and_snapshot():
    s = StatsService()
    s.increment_request(success=True)
    s.increment_request(success=False)
    s.record_inference_time(123.4)

    snap = s.snapshot()
    assert snap["total_requests"] == 2
    assert snap["successful_requests"] == 1
    assert snap["failed_requests"] == 1
    assert snap["average_inference_ms"] == 123.4
