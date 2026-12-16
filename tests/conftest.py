"""Shared checks for independent fitted copies and same-version reloads."""
import copy
import io
import pickle

import pytest


def _joblib(model):
    import joblib

    stream = io.BytesIO()
    joblib.dump(model, stream)
    stream.seek(0)
    return joblib.load(stream)


def _pickle(model):
    return pickle.loads(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))


@pytest.fixture(params=[copy.deepcopy, _pickle, _joblib], ids=["deepcopy", "pickle", "joblib"])
def restore(request):
    return request.param
