"""Distance diagnostics for evaluating a fixed fold design, not creating folds."""
from collections import Counter, defaultdict
import math

from qgis.PyQt.QtCore import QVariant
from qgis.core import (
    Qgis, QgsFeature, QgsFeatureSink, QgsField, QgsFields, QgsProcessing,
    QgsProcessingAlgorithm, QgsProcessingException, QgsProcessingOutputNumber,
    QgsProcessingParameterFeatureSink, QgsProcessingParameterFeatureSource,
    QgsProcessingParameterField, QgsProcessingParameterNumber, QgsSpatialIndex,
    QgsVariantUtils, QgsWkbTypes,
)


def distance_ecdf(left, right):
    """Yield (distance, F_left, F_right, area to next knot).

    Each sample has weight 1/n within its own empirical distribution.
    Distributions are right-continuous; beyond the last knot both equal 1.
    """
    a, b = Counter(left), Counter(right)
    na, nb = sum(a.values()), sum(b.values())
    if not na or not nb:
        raise ValueError("Both distance samples must be nonempty.")
    knots = sorted(a.keys() | b.keys())
    if not all(math.isfinite(d) and d >= 0 for d in knots):
        raise ValueError("Distances must be finite and nonnegative.")
    ca = cb = 0
    for i, d in enumerate(knots):
        ca += a[d]
        cb += b[d]
        gap = knots[i + 1] - d if i + 1 < len(knots) else 0.0
        yield d, ca / na, cb / nb, (abs(ca * nb - cb * na) / (na * nb)) * gap


def quantile(ordered, p):
    """Linear interpolation at (n-1)*p (type 7)."""
    i = (len(ordered) - 1) * p
    lo = math.floor(i)
    return ordered[lo] + (ordered[math.ceil(i)] - ordered[lo]) * (i - lo)


def nearest(index, point, coordinates):
    ids = index.nearestNeighbor(point, 1)
    if not ids:
        raise QgsProcessingException("No nearest training point found.")
    return min((math.hypot(point.x() - coordinates[i].x(), point.y() - coordinates[i].y()), i) for i in ids)


def build_index(features, feedback):
    index = QgsSpatialIndex()
    for feature in features:
        if feedback.isCanceled():
            return None
        if not index.addFeature(feature):
            raise QgsProcessingException(f"Could not index feature {feature.id()}.")
    return index


def point_of(feature):
    geom = feature.geometry()
    if geom.isNull() or geom.isEmpty() or geom.isMultipart() or geom.type() != QgsWkbTypes.PointGeometry:
        raise QgsProcessingException(f"Feature {feature.id()} is not a single point.")
    point = geom.asPoint()
    if not (math.isfinite(point.x()) and math.isfinite(point.y())):
        raise QgsProcessingException(f"Feature {feature.id()} has a nonfinite coordinate.")
    return point


def key_of(value, fid):
    if QgsVariantUtils.isNull(value) or not str(value).strip():
        raise QgsProcessingException(f"Missing fold on feature {fid}.")
    return str(value)


def write_table(alg, parameters, context, feedback, spec, rows):
    fields = QgsFields()
    for name, kind in spec:
        fields.append(QgsField(name, kind))
    sink, dest = alg.parameterAsSink(parameters, "OUTPUT", context, fields, QgsWkbTypes.NoGeometry)
    if sink is None:
        raise QgsProcessingException("Could not create the output table.")
    for row in rows:
        if feedback.isCanceled():
            return {}
        f = QgsFeature(fields)
        f.setAttributes(list(row))
        if not sink.addFeature(f, QgsFeatureSink.FastInsert):
            raise QgsProcessingException("Could not write a diagnostic row.")
    sink.finalize()
    feedback.setProgress(100)
    return {"OUTPUT": dest}


class DomainDistanceMatch(QgsProcessingAlgorithm):
    def name(self): return "domain_distance_match"
    def displayName(self): return "Prediction vs validation distance match"
    def group(self): return "Fold diagnostics"
    def groupId(self): return "fold_diagnostics"
    def createInstance(self): return DomainDistanceMatch()
    def shortHelpString(self):
        return ("Compare prediction points' nearest distances to all training samples against "
                "each held-out sample's nearest distance to the retained training samples. Inputs "
                "must share an appropriate projected metre CRS. Output is the exact empirical "
                "CDF knot table and W1 in metres (smaller is closer). Prediction points have equal "
                "weight, so clustered prediction samples represent clustered demand. This does "
                "not search for a fold design and does not measure model accuracy.")
    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterFeatureSource("TRAIN", "Training points with fold assignments", [QgsProcessing.TypeVectorPoint]))
        self.addParameter(QgsProcessingParameterField("FOLD", "Fold field", "knndm_fold", "TRAIN"))
        self.addParameter(QgsProcessingParameterFeatureSource("TARGET", "Prediction points", [QgsProcessing.TypeVectorPoint]))
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT", "Empirical CDF comparison", QgsProcessing.TypeVector))
        self.addOutput(QgsProcessingOutputNumber("W1_M", "Empirical Wasserstein-1 distance (m)"))
        self.addOutput(QgsProcessingOutputNumber("N_CV", "Validation point count"))
        self.addOutput(QgsProcessingOutputNumber("N_TARGET", "Prediction point count"))
    def processAlgorithm(self, parameters, context, feedback):
        train = self.parameterAsSource(parameters, "TRAIN", context)
        target = self.parameterAsSource(parameters, "TARGET", context)
        if train is None or target is None:
            raise QgsProcessingException("Select training and prediction layers.")
        crs = train.sourceCrs()
        if not crs.isValid() or crs.isGeographic() or crs.mapUnits() != Qgis.DistanceUnit.Meters or crs != target.sourceCrs():
            raise QgsProcessingException("Use the same projected metre CRS for both point layers.")
        fold_name = self.parameterAsString(parameters, "FOLD", context)
        field = train.fields().indexFromName(fold_name)
        if field < 0:
            raise QgsProcessingException("Select a valid fold field.")
        features, points, groups = {}, {}, defaultdict(list)
        for f in train.getFeatures():
            if feedback.isCanceled():
                return {}
            features[f.id()] = f
            points[f.id()] = point_of(f)
            groups[key_of(f[field], f.id())].append(f.id())
        if len(groups) < 2:
            raise QgsProcessingException("At least two nonempty folds are required.")
        if len(groups) * len(features) > 2_000_000:
            raise QgsProcessingException("Fold count × training size exceeds 2,000,000. Audit a smaller design.")
        if target.featureCount() > 250_000:
            raise QgsProcessingException("Use at most 250,000 prediction points.")
        cv, pred = [], []
        for test, ids in groups.items():
            i = build_index((features[fid] for fold, gs in groups.items() if fold != test for fid in gs), feedback)
            if i is None:
                return {}
            for fid in ids:
                if feedback.isCanceled():
                    return {}
                cv.append(nearest(i, points[fid], points)[0])
            feedback.setProgress(60 * len(cv) / len(features))
        i = build_index(features.values(), feedback)
        if i is None:
            return {}
        for f in target.getFeatures():
            if feedback.isCanceled():
                return {}
            if len(pred) >= 250_000:
                raise QgsProcessingException("Use at most 250,000 prediction points.")
            pred.append(nearest(i, point_of(f), points)[0])
        try:
            table = list(distance_ecdf(cv, pred))
        except ValueError as exc:
            raise QgsProcessingException(str(exc)) from exc
        spec = [(s, QVariant.Double) for s in ("dist_m", "cv_cdf", "pred_cdf", "area_next")]
        outputs = write_table(self, parameters, context, feedback, spec, table)
        if outputs:
            outputs.update(W1_M=math.fsum(r[3] for r in table), N_CV=len(cv), N_TARGET=len(pred))
        return outputs


class FoldDistanceSummary(QgsProcessingAlgorithm):
    def name(self): return "fold_distance_summary"
    def displayName(self): return "Fold separation summary"
    def group(self): return "Fold diagnostics"
    def groupId(self): return "fold_diagnostics"
    def createInstance(self): return FoldDistanceSummary()
    def shortHelpString(self):
        return ("Summarize measured held-out-to-training distances per fold. Use the output of "
                "'Nearest training point by held-out fold' or supply a numeric distance field "
                "in metres. Counts, proportion of all samples, min, median and p90 reveal "
                "imbalanced folds; count and percentage strictly below the cutoff identify "
                "close samples. Quantiles use linear interpolation (R type 7).")
    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterFeatureSource("INPUT", "Measured held-out samples"))
        self.addParameter(QgsProcessingParameterField("FOLD", "Fold field", "knndm_fold", "INPUT"))
        self.addParameter(QgsProcessingParameterField("DISTANCE", "Held-out distance field (m)", "nn_dist_m", "INPUT", QgsProcessingParameterField.Numeric))
        self.addParameter(QgsProcessingParameterNumber("CUTOFF", "Close-sample cutoff (m)", QgsProcessingParameterNumber.Double, 50.0, False, 0.0))
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT", "Fold separation summary", QgsProcessing.TypeVector))
    def processAlgorithm(self, parameters, context, feedback):
        source = self.parameterAsSource(parameters, "INPUT", context)
        if source is None:
            raise QgsProcessingException("Select a sample layer or table.")
        fi = source.fields().indexFromName(self.parameterAsString(parameters, "FOLD", context))
        di = source.fields().indexFromName(self.parameterAsString(parameters, "DISTANCE", context))
        cutoff = self.parameterAsDouble(parameters, "CUTOFF", context)
        if min(fi, di) < 0 or fi == di or not math.isfinite(cutoff) or cutoff < 0:
            raise QgsProcessingException("Select different valid fields and a finite nonnegative cutoff.")
        groups = defaultdict(list)
        for f in source.getFeatures():
            if feedback.isCanceled():
                return {}
            try:
                d = float(f[di])
            except (TypeError, ValueError, OverflowError) as exc:
                raise QgsProcessingException(f"Invalid distance on feature {f.id()}.") from exc
            if not math.isfinite(d) or d < 0:
                raise QgsProcessingException(f"Invalid distance on feature {f.id()}.")
            groups[key_of(f[fi], f.id())].append(d)
        if len(groups) < 2:
            raise QgsProcessingException("At least two nonempty folds are required.")
        n = sum(map(len, groups.values()))
        spec = [("fold", QVariant.String), ("n", QVariant.LongLong), ("share_pct", QVariant.Double),
                ("min_m", QVariant.Double), ("median_m", QVariant.Double), ("p90_m", QVariant.Double),
                ("near_n", QVariant.LongLong), ("near_pct", QVariant.Double), ("cutoff_m", QVariant.Double)]
        def rows():
            for name, sample in sorted(groups.items()):
                ds = sorted(sample)
                count = sum(d < cutoff for d in ds)
                yield name, len(ds), 100 * len(ds) / n, ds[0], quantile(ds, .5), quantile(ds, .9), count, 100 * count / len(ds), cutoff
        return write_table(self, parameters, context, feedback, spec, rows())


class GroupLeakageAudit(QgsProcessingAlgorithm):
    def name(self): return "group_leakage_audit"
    def displayName(self): return "Repeated-group leakage audit"
    def group(self): return "Fold diagnostics"
    def groupId(self): return "fold_diagnostics"
    def createInstance(self): return GroupLeakageAudit()
    def shortHelpString(self):
        return ("Check whether repeated observations from the same site, plot, subject, or "
                "other validation group were assigned to multiple folds. Such an assignment "
                "puts the same group into held-out and training data. A group × fold row "
                "reports test and off-fold counts for each leaking group. Missing keys are "
                "rejected: choose a stable and complete grouping field. No folds are modified.")
    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterFeatureSource("INPUT", "Samples with fold and group fields"))
        self.addParameter(QgsProcessingParameterField("FOLD", "Fold field", "knndm_fold", "INPUT"))
        self.addParameter(QgsProcessingParameterField("GROUP", "Independent group identifier", parentLayerParameterName="INPUT"))
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT", "Leaking groups by fold", QgsProcessing.TypeVector))
        self.addOutput(QgsProcessingOutputNumber("N_GROUPS", "Total validation groups"))
        self.addOutput(QgsProcessingOutputNumber("LEAK_GROUPS", "Groups found in multiple folds"))
        self.addOutput(QgsProcessingOutputNumber("LEAK_POINTS", "Samples from leaking groups"))
    def processAlgorithm(self, parameters, context, feedback):
        source = self.parameterAsSource(parameters, "INPUT", context)
        if source is None:
            raise QgsProcessingException("Select a sample layer or table.")
        fi, gi = (source.fields().indexFromName(self.parameterAsString(parameters, key, context))
                  for key in ("FOLD", "GROUP"))
        if min(fi, gi) < 0 or fi == gi:
            raise QgsProcessingException("Select distinct valid fold and group fields.")
        groups, total_folds = defaultdict(Counter), set()
        for f in source.getFeatures():
            if feedback.isCanceled():
                return {}
            fold = key_of(f[fi], f.id())
            raw = f[gi]
            if QgsVariantUtils.isNull(raw) or not str(raw).strip():
                raise QgsProcessingException(f"Missing validation group on feature {f.id()}.")
            group = str(raw)
            groups[group][fold] += 1
            total_folds.add(fold)
        if len(total_folds) < 2:
            raise QgsProcessingException("At least two nonempty folds are required.")
        leaks = {g: freqs for g, freqs in groups.items() if len(freqs) > 1}
        spec = [("group_id", QVariant.String), ("fold", QVariant.String),
                ("held_out", QVariant.LongLong), ("in_train", QVariant.LongLong),
                ("fold_count", QVariant.LongLong)]
        def rows():
            for group, freqs in sorted(leaks.items()):
                n = sum(freqs.values())
                for fold, test in sorted(freqs.items()):
                    yield group, fold, test, n-test, len(freqs)
        outputs = write_table(self, parameters, context, feedback, spec, rows())
        if outputs:
            outputs.update(N_GROUPS=len(groups), LEAK_GROUPS=len(leaks),
                           LEAK_POINTS=sum(sum(x.values()) for x in leaks.values()))
        return outputs
