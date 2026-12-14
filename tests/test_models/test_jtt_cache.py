# ABOUTME: Verify JTTModel instantiation behavior
# ABOUTME: Model reuse happens at the phase level, not via singleton pattern


def test_jtt_creates_separate_instances():
    """JTTModel creates distinct instances; reuse is managed by phases."""
    from simo.models.jtt import JTTModel

    m1 = JTTModel()
    m2 = JTTModel()
    assert m1 is not m2

