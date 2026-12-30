import pytest
import torch

from spotcheck.data.dataset import SpotDataset, load_split, make_loader

small = load_split("train").sample(32, random_state=0)


def test_item_has_the_format_that_the_model_needs():
    x, y = SpotDataset(small)[0]
    assert x.shape == (3, 128, 128) and x.dtype == torch.float32
    assert y.item() == small["label"].iloc[0] and y.dtype == torch.float32


def test_only_training_images_change():
    plain, training = SpotDataset(small), SpotDataset(small, augmented=True)
    assert torch.equal(plain[0][0], plain[0][0])
    assert any(not torch.equal(training[i][0], training[i][0]) for i in range(5))


def test_every_epoch_is_new_but_a_seed_repeats_it():
    def two_epochs():
        loader = make_loader(small, training=True, batch_size=16, workers=2, seed=3)
        return [torch.cat([x for x, _ in loader]) for _ in range(2)]
    a, b = two_epochs(), two_epochs()
    assert not torch.equal(a[0], a[1])
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_validation_keeps_the_order():
    loader = make_loader(small, training=False, batch_size=10, workers=0)
    labels = torch.cat([y for _, y in loader])
    assert labels.tolist() == small["label"].tolist()


def test_test_sets_are_locked():
    with pytest.raises(ValueError):
        load_split("test_new_day")