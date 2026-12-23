"""Track validation loss during training.

``SimpleEarlyStopper.should_stop(loss)`` returns true after two consecutive
observations without improvement or immediately for a nonfinite loss.
Create a fresh instance for each training run.

.. code-block:: python

    from network_dismantling.utils import SimpleEarlyStopper

    stop = SimpleEarlyStopper()
    assert [stop.should_stop(x) for x in (0.8, 0.6, 0.7, 0.7)] == [
        False, False, False, True
    ]
"""

from .early_stopper import SimpleEarlyStopper

__all__ = ["SimpleEarlyStopper"]
