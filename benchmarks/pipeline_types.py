"""CPython 3.12: mypy --follow-imports=silent benchmarks/pipeline_types.py"""
from typing import assert_type

import numpy as np
from numpy.typing import NDArray
from sklearn_rust import OrdinalEncoder, Pipeline


class NamedPipeline(Pipeline):
    pass


model = NamedPipeline([("encode", OrdinalEncoder())])
fitted = model.set_params(encode__handle_unknown="use_encoded_value",
                          encode__unknown_value=-1).fit([["Oslo"], ["Espoo"]])
assert_type(fitted, NamedPipeline)
assert_type(fitted.get_feature_names_out(["city"]), NDArray[np.object_])
