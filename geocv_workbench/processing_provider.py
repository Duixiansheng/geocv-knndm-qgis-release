from collections import Counter
import heapq
import math
from qgis.PyQt.QtCore import QVariant
from qgis.core import (
    Qgis, QgsFeature, QgsFeatureSink, QgsField, QgsFields, QgsProcessing,
    QgsProcessingAlgorithm, QgsProcessingException, QgsProcessingParameterFeatureSink,
    QgsProcessingParameterField, QgsSpatialIndex, QgsVariantUtils,
    QgsProcessingParameterFeatureSource, QgsProcessingParameterNumber, QgsProcessingProvider,
)


def assign_folds(counts, k):
    if len(counts) < k:
        raise ValueError("Fewer occupied blocks than folds. Reduce fold count or block size.")
    load = [(0, fold) for fold in range(1, k + 1)]
    heapq.heapify(load)
    folds = {}
    for cell, size in sorted(counts.items(), key=lambda row: (-row[1], row[0])):
        n, fold = heapq.heappop(load)
        folds[cell] = fold
        heapq.heappush(load, (n + size, fold))
    return folds


class SpatialGridFolds(QgsProcessingAlgorithm):
    def name(self): return "spatial_grid_folds"
    def displayName(self): return "Spatial grid folds"
    def group(self): return "Fold generation"
    def groupId(self): return "fold_generation"
    def createInstance(self): return SpatialGridFolds()
    def shortHelpString(self):
        return ("Assign each single point to a fixed square block in a projected metre CRS. "
                "Entire blocks enter the same fold; folds are balanced approximately by sample count. "
                "Grid origin is (0,0) in the layer's coordinate system. Adjacent blocks can be in "
                "different folds, so this does not ensure a train/test buffer or class balance.")
    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterFeatureSource("INPUT", "Sample points", [QgsProcessing.TypeVectorPoint]))
        self.addParameter(QgsProcessingParameterNumber("SIZE", "Grid size (m)", QgsProcessingParameterNumber.Double, 1000, False, 0.000001))
        self.addParameter(QgsProcessingParameterNumber("FOLDS", "Number of folds", QgsProcessingParameterNumber.Integer, 5, False, 2, 100))
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT", "Points with block and fold", QgsProcessing.TypeVectorPoint))
    def processAlgorithm(self, parameters, context, feedback):
        source = self.parameterAsSource(parameters, "INPUT", context)
        size = self.parameterAsDouble(parameters, "SIZE", context)
        k = self.parameterAsInt(parameters, "FOLDS", context)
        if source is None:
            raise QgsProcessingException("Select an existing point layer.")
        crs = source.sourceCrs()
        if not crs.isValid() or crs.isGeographic() or crs.mapUnits() != Qgis.DistanceUnit.Meters:
            raise QgsProcessingException("Reproject the input layer to an appropriate projected metre CRS.")
        if not math.isfinite(size) or size <= 0 or not 2 <= k <= 100:
            raise QgsProcessingException("Invalid grid size or fold count.")
        fields = QgsFields(source.fields())
        if any(x.lower() in {"tf_block", "tf_fold"} for x in fields.names()):
            raise QgsProcessingException("Input already has tf_block or tf_fold fields.")
        fields.append(QgsField("tf_block", QVariant.String))
        fields.append(QgsField("tf_fold", QVariant.Int))
        by_id, counts = {}, Counter()
        for feat in source.getFeatures():
            if feedback.isCanceled():
                return {}
            geom = feat.geometry()
            if geom.isNull() or geom.isEmpty() or geom.isMultipart():
                raise QgsProcessingException(f"Feature {feat.id()} is not a single valid point.")
            pt = geom.asPoint()
            xy = (pt.x() / size, pt.y() / size)
            if not all(math.isfinite(v) for v in xy):
                raise QgsProcessingException(f"Invalid coordinate for feature {feat.id()}.")
            cell = tuple(math.floor(v) for v in xy)
            by_id[feat.id()] = cell
            counts[cell] += 1
        try:
            folds = assign_folds(counts, k)
        except ValueError as exc:
            raise QgsProcessingException(str(exc)) from exc
        sink, dest = self.parameterAsSink(parameters, "OUTPUT", context, fields, source.wkbType(), crs)
        if sink is None:
            raise QgsProcessingException("Could not create output layer.")
        n = max(1, len(by_id))
        for i, feat in enumerate(source.getFeatures(), 1):
            if feedback.isCanceled():
                return {}
            cell = by_id[feat.id()]
            new = QgsFeature(fields)
            new.setGeometry(feat.geometry())
            new.setAttributes(feat.attributes() + [f"{cell[0]},{cell[1]}", folds[cell]])
            if not sink.addFeature(new, QgsFeatureSink.FastInsert):
                raise QgsProcessingException(f"Could not write feature {feat.id()}.")
            feedback.setProgress(100 * i / n)
        sink.finalize()
        return {"OUTPUT": dest}


class FoldDistance(QgsProcessingAlgorithm):
    """Report true held-out-point to training-point distance, not a fold design."""
    def name(self): return "fold_nearest_training"
    def displayName(self): return "Nearest training point by held-out fold"
    def group(self): return "Fold diagnostics"
    def groupId(self): return "fold_diagnostics"
    def createInstance(self): return FoldDistance()
    def shortHelpString(self):
        return ("For every point, calculate planar distance (metres) to the nearest point "
                "with a different fold. Outputs nn_dist_m and nn_train_id. Measured separation, "
                "not a train/test buffer or a reproduction of NNDM fold matching.")
    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterFeatureSource("INPUT", "Points with fold field", [QgsProcessing.TypeVectorPoint]))
        self.addParameter(QgsProcessingParameterField("FOLD", "Fold field", "tf_fold", "INPUT"))
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT", "Points with training distance", QgsProcessing.TypeVectorPoint))
    def processAlgorithm(self, parameters, context, feedback):
        source = self.parameterAsSource(parameters, "INPUT", context)
        if source is None:
            raise QgsProcessingException("Select a point layer.")
        crs = source.sourceCrs()
        if not crs.isValid() or crs.isGeographic() or crs.mapUnits() != Qgis.DistanceUnit.Meters:
            raise QgsProcessingException("Reproject the input to a projected metre CRS.")
        fidx = source.fields().indexFromName(self.parameterAsString(parameters, "FOLD", context))
        if fidx < 0:
            raise QgsProcessingException("Select a valid fold field.")
        fields = QgsFields(source.fields())
        if any(k.lower() in {"nn_dist_m", "nn_train_id"} for k in fields.names()):
            raise QgsProcessingException("Input already contains diagnostic output field names.")
        fields.append(QgsField("nn_dist_m", QVariant.Double))
        fields.append(QgsField("nn_train_id", QVariant.LongLong))
        grouped, points, features = {}, {}, {}
        for feat in source.getFeatures():
            if feedback.isCanceled():
                return {}
            group = feat[fidx]
            g = feat.geometry()
            if QgsVariantUtils.isNull(group) or not str(group).strip():
                raise QgsProcessingException(f"Missing fold on feature {feat.id()}.")
            if g.isNull() or g.isEmpty() or g.isMultipart():
                raise QgsProcessingException(f"Feature {feat.id()} is not a valid single point.")
            point = g.asPoint()
            if not (math.isfinite(point.x()) and math.isfinite(point.y())):
                raise QgsProcessingException(f"Feature {feat.id()} has a nonfinite coordinate.")
            fid = feat.id()
            group = str(group)
            grouped.setdefault(group, []).append(fid)
            features[fid], points[fid] = feat, point
        if len(grouped) < 2:
            raise QgsProcessingException("At least two nonempty folds are required.")
        results = {}
        for hold in sorted(grouped):
            index = QgsSpatialIndex()
            for train, ids in grouped.items():
                if train == hold:
                    continue
                for fid in ids:
                    if feedback.isCanceled():
                        return {}
                    if not index.addFeature(features[fid]):
                        raise QgsProcessingException("Could not index training point.")
            for fid in grouped[hold]:
                if feedback.isCanceled():
                    return {}
                pos = points[fid]
                nearest = index.nearestNeighbor(pos, 1)
                if not nearest:
                    raise QgsProcessingException("No training point found for a held-out fold.")
                results[fid] = min((math.hypot(pos.x()-points[n].x(), pos.y()-points[n].y()), n) for n in nearest)
                feedback.setProgress(90.0*len(results)/len(points))
        sink, dest = self.parameterAsSink(parameters, "OUTPUT", context, fields, source.wkbType(), crs)
        if sink is None:
            raise QgsProcessingException("Could not create output layer.")
        for fid, old in features.items():
            if feedback.isCanceled():
                return {}
            new = QgsFeature(fields)
            new.setGeometry(old.geometry())
            new.setAttributes(old.attributes()+list(results[fid]))
            if not sink.addFeature(new, QgsFeatureSink.FastInsert):
                raise QgsProcessingException(f"Could not write feature {fid}.")
        sink.finalize()
        feedback.setProgress(100)
        return {"OUTPUT": dest}


class Provider(QgsProcessingProvider):
    def id(self): return "geocv_workbench"
    def name(self): return "GeoCV Workbench"
    def loadAlgorithms(self):
        self.addAlgorithm(SpatialGridFolds())
        self.addAlgorithm(FoldDistance())
        from .paper_knndm import KnndmReference
        self.addAlgorithm(KnndmReference())
        from .native_processing import NativeKnndm
        self.addAlgorithm(NativeKnndm())
        from .domain_diagnostics import DomainDistanceMatch, FoldDistanceSummary, GroupLeakageAudit
        self.addAlgorithm(DomainDistanceMatch())
        self.addAlgorithm(FoldDistanceSummary())
        self.addAlgorithm(GroupLeakageAudit())
        from .fold_workflow import FoldClassCoverage, FoldManifest, RandomBaseline
        self.addAlgorithm(FoldClassCoverage())
        self.addAlgorithm(FoldManifest())
        self.addAlgorithm(RandomBaseline())
        from .oof_evaluation import BinaryOOF, RegressionOOF, PairedRegression
        self.addAlgorithm(BinaryOOF())
        self.addAlgorithm(RegressionOOF())
        self.addAlgorithm(PairedRegression())
        from .spatial_inputs import RasterDomainPoints, PolygonSampleGroups, BufferedSplitManifest
        self.addAlgorithm(RasterDomainPoints())
        self.addAlgorithm(PolygonSampleGroups())
        self.addAlgorithm(BufferedSplitManifest())
        from .validation_designs import GroupBalancedFolds, NestedFoldManifest, CompareFoldDesigns
        self.addAlgorithm(GroupBalancedFolds())
        self.addAlgorithm(NestedFoldManifest())
        self.addAlgorithm(CompareFoldDesigns())
        from .reproducible_models import RidgeOOFBaseline, SpatialResidualJoin, ValidationFingerprint
        self.addAlgorithm(RidgeOOFBaseline())
        self.addAlgorithm(SpatialResidualJoin())
        self.addAlgorithm(ValidationFingerprint())
