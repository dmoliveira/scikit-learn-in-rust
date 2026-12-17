"""CPython 3.12: mypy --follow-imports=silent benchmarks/pipeline_types.py"""
from collections.abc import Hashable
from typing import Literal, assert_type

import numpy as np
from numpy.typing import NDArray
from sklearn_rust import ColumnTransformer, DictVectorizer, OrdinalEncoder, PatchExtractor, Pipeline
from sklearn_rust.compose import ColumnLineage, PartialColumns


class NamedPipeline(Pipeline):
    pass


model = NamedPipeline([("encode", OrdinalEncoder())])
fitted = model.set_params(encode__handle_unknown="use_encoded_value",
                          encode__unknown_value=-1).fit([["Oslo"], ["Espoo"]])
assert_type(fitted, NamedPipeline)
assert_type(fitted.get_feature_names_out(["city"]), NDArray[np.object_])

columns = ColumnTransformer([], remainder="drop").set_params(remainder="passthrough").fit([[3]])
assert_type(columns, ColumnTransformer)
assert_type(columns.lineage_[0], ColumnLineage)
assert_type(columns.inverse_transform([[4]]), NDArray[np.object_])
part = columns.inverse_transform([[4]], partial=True)
assert_type(part, PartialColumns)
assert_type(part.missing, NDArray[np.bool_])
assert_type(part.reasons, dict[int, str])


class Windows(PatchExtractor):
    pass


images = np.arange(18).reshape(2, 3, 3)
patches = Windows(patch_size=(2, 2)).set_params(max_patches=2, random_state=0).fit(images)
assert_type(patches, Windows)
assert_type(patches.transform(images), NDArray[np.float64])
assert_type(patches.fit_transform(images), NDArray[np.float64])


class Sensors(DictVectorizer):
    pass


class Readings(dict[Hashable, np.generic]):
    pass


records = [{1: 2, "1": 3, "z": 0}, {}]
sensors = Sensors(sort=False).fit(iter(records)).restrict([1, 0], indices=True)
assert_type(sensors, Sensors)
assert_type(sensors.feature_names_, list[Hashable])
assert_type(sensors.vocabulary_, dict[Hashable, int])
assert_type(sensors.get_feature_names_out(), NDArray[np.object_])
encoded = sensors.transform(records)
if isinstance(encoded, np.ndarray):
    assert_type(encoded, NDArray[np.generic])
else:
    assert_type(encoded.format, Literal["csr"])
    assert_type(encoded.toarray(), NDArray[np.generic])
assert_type(sensors.inverse_transform(encoded), list[dict[Hashable, np.generic]])
restored = sensors.inverse_transform(encoded, dict_type=Readings)
assert_type(restored, list[Readings])
assert list(restored[0].items()) == [("1", 3), (1, 2)]
