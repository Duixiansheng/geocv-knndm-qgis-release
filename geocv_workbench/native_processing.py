"""QGIS adapter for independently implemented projected kNNDM."""

import math

from qgis.PyQt.QtCore import QMetaType
from qgis.core import (
    Qgis, QgsFeature, QgsFeatureSink, QgsField, QgsFields, QgsProcessing,
    QgsProcessingAlgorithm, QgsProcessingException, QgsProcessingOutputNumber,
    QgsProcessingParameterFeatureSink, QgsProcessingParameterFeatureSource, QgsProcessingParameterNumber,
)


class NativeKnndm(QgsProcessingAlgorithm):
    def name(self):
        return "knndm_native"

    def displayName(self):
        return "kNNDM spatial folds (native Ward)"

    def group(self):
        return "Paper algorithms"

    def groupId(self):
        return "paper_algorithms"

    def createInstance(self):
        return NativeKnndm()

    def shortHelpString(self):
        return (
            "Choose kNNDM folds based on nearest-neighbour distance matching, using SciPy "
            "and projected point layers in the same metre CRS. Up to 5,000 training and "
            "100,000 prediction points. The native implementation uses Ward hierarchical "
            "clustering or a seeded random fallback. W is a distance-distribution match score."
        )

    def initAlgorithm(self, config=None):
        for key, label in (("TRAIN", "Training points"), ("TARGET", "Prediction domain points")):
            self.addParameter(QgsProcessingParameterFeatureSource(key, label, [QgsProcessing.TypeVectorPoint]))
        for key, label, kind, default, minimum, maximum in (
            ("K", "Fold count", QgsProcessingParameterNumber.Integer, 5, 2, 100),
            ("MAXP", "Maximum fold fraction", QgsProcessingParameterNumber.Double, 0.5, 0.01, 0.99),
            ("SEED", "Random fallback seed", QgsProcessingParameterNumber.Integer, 123, 0, 2147483647),
        ):
            self.addParameter(QgsProcessingParameterNumber(key, label, kind, default, False, minimum, maximum))
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT", "Training points with fold IDs", QgsProcessing.TypeVectorPoint))
        self.addOutput(QgsProcessingOutputNumber("W", "Wasserstein distance (m)"))
        self.addOutput(QgsProcessingOutputNumber("KS_P", "One-sided KS test p-value"))
        self.addOutput(QgsProcessingOutputNumber("Q", "Selected cluster count (0 for random folds)"))

    def _read(self, source, limit, feedback, keep_features=False):
        features, coordinates = [], []
        for feature in source.getFeatures():
            if feedback.isCanceled():
                break
            geometry = feature.geometry()
            if geometry.isNull() or geometry.isEmpty() or geometry.isMultipart():
                raise QgsProcessingException(f"Feature {feature.id()} must contain a single point")
            point = geometry.asPoint()
            coordinate = (point.x(), point.y())
            if not all(map(math.isfinite, coordinate)):
                raise QgsProcessingException(f"Feature {feature.id()} has an invalid coordinate")
            coordinates.append(coordinate)
            if len(coordinates) > limit:
                raise QgsProcessingException(f"The tool accepts at most {limit:,} points per input of this type")
            if keep_features:
                features.append(feature)
        return coordinates, features

    def processAlgorithm(self, parameters, context, feedback):
        try:
            from .knndm_native import knndm
        except ImportError as error:
            raise QgsProcessingException("The native tool requires SciPy in QGIS Python.") from error
        training = self.parameterAsSource(parameters, "TRAIN", context)
        prediction = self.parameterAsSource(parameters, "TARGET", context)
        if training is None or prediction is None:
            raise QgsProcessingException("Select both point layers")
        crs = training.sourceCrs()
        if (not crs.isValid() or crs.isGeographic() or crs.mapUnits() != Qgis.DistanceUnit.Meters
                or crs != prediction.sourceCrs()):
            raise QgsProcessingException("Both point layers must use the same projected metre CRS")
        fields = QgsFields(training.fields())
        if any(name.casefold() in {"knndm_fold", "knndm_cv_m"} for name in fields.names()):
            raise QgsProcessingException("The training layer already contains a kNNDM output field")
        fields.append(QgsField("knndm_fold", QMetaType.Int))
        fields.append(QgsField("knndm_cv_m", QMetaType.Double))
        points, features = self._read(training, 5000, feedback, keep_features=True)
        target, _ = self._read(prediction, 100000, feedback)
        if feedback.isCanceled():
            return {}
        try:
            result = knndm(points, target, self.parameterAsInt(parameters, "K", context),
                           max_fold_proportion=self.parameterAsDouble(parameters, "MAXP", context),
                           seed=self.parameterAsInt(parameters, "SEED", context))
        except ValueError as error:
            raise QgsProcessingException(str(error)) from error
        if feedback.isCanceled():
            return {}
        sink, output = self.parameterAsSink(parameters, "OUTPUT", context, fields, training.wkbType(), crs)
        if sink is None:
            raise QgsProcessingException(self.invalidSinkError(parameters, "OUTPUT"))
        for source, fold, distance in zip(features, result.folds, result.cv_distances):
            feature = QgsFeature(fields)
            feature.setGeometry(source.geometry())
            feature.setAttributes(source.attributes() + [int(fold), float(distance)])
            if not sink.addFeature(feature, QgsFeatureSink.FastInsert):
                raise QgsProcessingException(self.writeFeatureError(sink, parameters, "OUTPUT"))
        sink.finalize()
        return {"OUTPUT": output, "W": result.wasserstein, "KS_P": result.ks_pvalue,
                "Q": result.selected_clusters or 0}
