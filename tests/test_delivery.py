"""One whole delivery in PyBullet, without a window."""

from albert.sim import World
from albert.task import Delivery


def test_bottle_is_delivered_from_table_to_table():
    world = World(bottle_spot=0)
    try:
        result = Delivery(world).run(0, 4)
    finally:
        world.close()
    assert result.success, result.failed_at
    assert result.bottle_error_m < 0.1
