"""Times are bound as naive UTC: the columns have no time zone, and asyncpg refuses aware ones."""

from datetime import UTC, datetime, timedelta, timezone

from sqlalchemy.dialects import postgresql

from agentpool_storage.sql_provider.models import UTCDateTime


def test_aware_times_are_bound_as_naive_utc() -> None:
    value = datetime(2026, 3, 1, 14, 0, tzinfo=timezone(timedelta(hours=2)))

    bound = UTCDateTime().process_bind_param(value, postgresql.dialect())

    assert bound == datetime(2026, 3, 1, 12, 0, tzinfo=UTC).replace(tzinfo=None)
