# test_lid_sharding.py
#
# Tests for scripts/lid.py's shard_items(), which lets one input be split across
# several Slurm array tasks (each processing --num_shards/--shard_index of it)
# instead of one unbounded, unresumable run. See tests/conftest.py for why heavy
# deps are stubbed.
import pytest


def test_single_shard_returns_everything_unchanged(load_model_env):
    import lid

    items = list(range(10))
    assert lid.shard_items(items, num_shards=1, shard_index=0) == items


def test_four_shards_partition_the_input_exactly(load_model_env):
    import lid

    items = list(range(20))
    shards = [lid.shard_items(items, num_shards=4, shard_index=i) for i in range(4)]

    # disjoint, order-preserving, union reconstructs the original
    reassembled = [x for shard in shards for x in shard]
    assert reassembled == items


def test_uneven_split_distributes_remainder_without_loss_or_duplication(load_model_env):
    import lid

    items = list(range(11))  # 11 does not divide evenly into 4 shards
    shards = [lid.shard_items(items, num_shards=4, shard_index=i) for i in range(4)]

    sizes = sorted(len(s) for s in shards)
    assert sizes == [2, 3, 3, 3]  # nobody gets 0, nobody gets more than ceil(11/4)
    reassembled = [x for shard in shards for x in shard]
    assert reassembled == items


def test_shard_index_out_of_range_raises(load_model_env):
    import lid

    with pytest.raises(ValueError):
        lid.shard_items(list(range(10)), num_shards=4, shard_index=4)


def test_negative_shard_index_raises(load_model_env):
    import lid

    with pytest.raises(ValueError):
        lid.shard_items(list(range(10)), num_shards=4, shard_index=-1)


def test_output_filename_unsharded_matches_current_behavior(load_model_env):
    import lid

    assert lid.lid_output_filename(num_shards=1, shard_index=0) == "lid-outputs.jsonl"


def test_output_filename_sharded_carries_shard_suffix(load_model_env):
    import lid

    assert lid.lid_output_filename(num_shards=20, shard_index=3) == "lid-outputs.shard3of20.jsonl"
