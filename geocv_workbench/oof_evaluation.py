"""Summarize externally generated out-of-fold predictions; never fit or re-split."""
from collections import defaultdict
from itertools import groupby
import math

from qgis.PyQt.QtCore import QVariant
from qgis.core import (
    QgsProcessing, QgsProcessingAlgorithm, QgsProcessingException, QgsProcessingOutputNumber,
    QgsProcessingParameterFeatureSink, QgsProcessingParameterFeatureSource,
    QgsProcessingParameterField, QgsProcessingParameterString, QgsVariantUtils,
)

from .domain_diagnostics import key_of, write_table
from .fold_workflow import categorical, field_index

_MAX_ROWS = 250_000


def binary_metrics(rows, positive):
    """Non-interpolated AP and ROC AUC, grouping equal score thresholds."""
    n_pos = sum(label == positive for label, _ in rows)
    n_neg = len(rows) - n_pos
    if not n_pos or not n_neg:
        return n_pos, n_neg, None, None
    tp = fp = concordance_x2 = 0
    ap_parts = []
    ordered = sorted(rows, key=lambda x: x[1], reverse=True)
    for _, block in groupby(ordered, key=lambda x: x[1]):
        p = n = 0
        for label, _ in block:
            if label == positive:
                p += 1
            else:
                n += 1
        tp += p
        fp += n
        ap_parts.append((p / n_pos) * (tp / (tp + fp)))
        concordance_x2 += p * (2 * (n_neg - fp) + n)
    return n_pos, n_neg, math.fsum(ap_parts), concordance_x2 / (2 * n_pos * n_neg)


def regression_metrics(rows):
    n = len(rows)
    mean = math.fsum(y for y, _ in rows) / n
    err = [yh-y for y, yh in rows]
    sse = math.fsum(e*e for e in err)
    sst = math.fsum((y-mean)**2 for y, _ in rows)
    r2 = 1.0-sse/sst if sst > 0 and any(y != rows[0][0] for y, _ in rows) else None
    if r2 is not None and not math.isfinite(r2):
        r2 = None
    return math.fsum(map(abs, err))/n, math.sqrt(sse/n), math.fsum(err)/n, r2


def numeric(value, field, fid):
    if QgsVariantUtils.isNull(value):
        raise QgsProcessingException(f"Missing {field} on feature {fid}.")
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise QgsProcessingException(f"Invalid {field} on feature {fid}.") from exc
    if not math.isfinite(num) or abs(num) > 1e140:
        raise QgsProcessingException(f"{field} must be finite and within a safe numeric range, feature {fid}.")
    return num


def fields_for(algorithm, config, suffix="", label="", with_fold=True, classification=False):
    source = "INPUT" + suffix
    algorithm.addParameter(QgsProcessingParameterFeatureSource(source, label or "Out-of-fold predictions"))
    def field(n, descr, default=None, form=QgsProcessingParameterField.Any):
        algorithm.addParameter(QgsProcessingParameterField(n+suffix, descr, default, source, form))
    field("ID", "Unique sample ID")
    if with_fold:
        field("FOLD", "Held-out fold", "knndm_fold")
    field("TRUTH", "Observed class" if classification else "Observed value", form=QgsProcessingParameterField.Any if classification else QgsProcessingParameterField.Numeric)
    field("PRED", "Positive-class score" if classification else "Predicted value", form=QgsProcessingParameterField.Numeric)


def read_oof(algorithm, parameters, context, feedback, suffix="", with_fold=True, classification=False):
    source = algorithm.parameterAsSource(parameters, "INPUT"+suffix, context)
    if source is None:
        raise QgsProcessingException("Select an out-of-fold prediction table or layer.")
    ii, yi, pi = (field_index(algorithm, source, parameters, context, field+suffix)
                  for field in ("ID", "TRUTH", "PRED"))
    fi = field_index(algorithm, source, parameters, context, "FOLD"+suffix) if with_fold else -1
    if len(set([ii, yi, pi, fi])) != 4:
        raise QgsProcessingException("ID, fold, observed and predicted fields must be distinct.")
    records, folds = {}, defaultdict(list)
    for f in source.getFeatures():
        if feedback.isCanceled():
            return None
        if len(records) >= _MAX_ROWS:
            raise QgsProcessingException("Use at most 250,000 prediction rows in each input.")
        sid = categorical(f[ii], "sample ID", f.id())
        if sid in records:
            raise QgsProcessingException(f"Duplicate sample ID on feature {f.id()}.")
        value = (categorical if classification else numeric)(f[yi], "observed value", f.id())
        pred = numeric(f[pi], "prediction", f.id())
        records[sid] = (value, pred)
        if with_fold:
            folds[key_of(f[fi], f.id())].append((value, pred))
    if not records or (with_fold and len(folds) < 2):
        raise QgsProcessingException("Supply predictions from at least two nonempty folds." if with_fold else "Supply a nonempty prediction table.")
    return records, folds


def table_spec(strings, ints, doubles):
    return [(n, kind) for names, kind in ((strings, QVariant.String),
                                          (ints, QVariant.LongLong),
                                          (doubles, QVariant.Double)) for n in names]


class BinaryOOF(QgsProcessingAlgorithm):
    def name(self): return "binary_oof"
    def displayName(self): return "Out-of-fold binary ranking report"
    def group(self): return "Prediction evaluation"
    def groupId(self): return "prediction_evaluation"
    def createInstance(self): return BinaryOOF()
    def shortHelpString(self):
        return ("Evaluate supplied out-of-fold positive-class scores: non-interpolated average "
                "precision (AP) and ROC AUC with tied scores handled together. Reports per-fold "
                "and pooled scores separately. A single-class fold has null AP and AUC to avoid "
                "misleading comparisons. Pooled ranking assumes comparable scales across folds. "
                "This does not train a model or verify how input predictions were produced.")
    def initAlgorithm(self, config=None):
        fields_for(self, config, classification=True)
        self.addParameter(QgsProcessingParameterString("POS", "Positive class label (exact text)", "1"))
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT", "AP and ROC AUC by fold", QgsProcessing.TypeVector))
    def processAlgorithm(self, parameters, context, feedback):
        read = read_oof(self, parameters, context, feedback, classification=True)
        if read is None:
            return {}
        records, folds = read
        pos = self.parameterAsString(parameters, "POS", context)
        labels = {y for y, _ in records.values()}
        if len(labels) != 2 or pos not in labels:
            raise QgsProcessingException("Provide exactly two observed classes and select an existing positive class.")
        spec = table_spec(("scope","fold","status"), ("n_pos","n_neg"),("ap","roc_auc"))
        sets = [("pooled", "", list(records.values()))] + [("fold", f, rows) for f, rows in sorted(folds.items())]
        def rows():
            for scope, fold, sample in sets:
                p, n, ap, roc = binary_metrics(sample, pos)
                yield scope, fold, "ok" if p and n else "single_class", p, n, ap, roc
        return write_table(self, parameters, context, feedback, spec, rows())


class RegressionOOF(QgsProcessingAlgorithm):
    def name(self): return "regression_oof"
    def displayName(self): return "Out-of-fold regression error report"
    def group(self): return "Prediction evaluation"
    def groupId(self): return "prediction_evaluation"
    def createInstance(self): return RegressionOOF()
    def shortHelpString(self):
        return ("Summarize supplied out-of-fold numeric predictions: mean absolute error, root "
                "mean square error, mean signed error (prediction minus observed), and R². "
                "The pooled result weights each sample equally, not each fold equally. "
                "R² is null for one-row or constant-observation folds. No model is trained.")
    def initAlgorithm(self, config=None):
        fields_for(self, config)
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT", "Regression evaluation by fold", QgsProcessing.TypeVector))
    def processAlgorithm(self, parameters, context, feedback):
        read = read_oof(self, parameters, context, feedback)
        if read is None:
            return {}
        records, folds = read
        spec = table_spec(("scope","fold"), ("n",), ("mae","rmse","bias","r2"))
        sets = [("pooled", "",list(records.values()))] + [("fold",f,rows) for f,rows in sorted(folds.items())]
        rows = ((scope, fold, len(sample), *regression_metrics(sample)) for scope, fold, sample in sets)
        return write_table(self, parameters, context, feedback, spec, rows)


class PairedRegression(QgsProcessingAlgorithm):
    def name(self): return "paired_regression_oof"
    def displayName(self): return "Paired regression error comparison"
    def group(self): return "Prediction evaluation"
    def groupId(self): return "prediction_evaluation"
    def createInstance(self): return PairedRegression()
    def shortHelpString(self):
        return ("Compare two prediction tables for identical observed samples, joined by stable "
                "ID, even if folds or row order differ. All IDs and observed values must match. "
                "Reports per-sample absolute errors and B minus A, plus pooled MAE/RMSE deltas. "
                "Positive deltas mean B has higher error. Results are descriptive; this does "
                "not test statistical significance or assume spatially independent samples.")
    def initAlgorithm(self, config=None):
        fields_for(self, config, label="Reference predictions (A)", with_fold=False)
        fields_for(self, config, suffix="_B", label="Comparison predictions (B)", with_fold=False)
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT", "Matched sample errors", QgsProcessing.TypeVector))
        self.addOutput(QgsProcessingOutputNumber("DELTA_MAE", "MAE B minus MAE A"))
        self.addOutput(QgsProcessingOutputNumber("DELTA_RMSE", "RMSE B minus RMSE A"))
        self.addOutput(QgsProcessingOutputNumber("MATCHED", "Matched ID count"))
    def processAlgorithm(self, parameters, context, feedback):
        ra = read_oof(self, parameters, context, feedback, with_fold=False)
        if ra is None:
            return {}
        rb = read_oof(self, parameters, context, feedback, suffix="_B", with_fold=False)
        if rb is None:
            return {}
        a, b = ra[0], rb[0]
        if a.keys() != b.keys():
            raise QgsProcessingException(f"Sample ID sets differ: A-only {len(a.keys()-b.keys())}, B-only {len(b.keys()-a.keys())}.")
        different = sum(a[k][0] != b[k][0] for k in a)
        if different:
            raise QgsProcessingException(f"Observed values differ for {different} matched IDs.")
        spec = table_spec(("sample_id",), (), ("observed","pred_a","pred_b","abs_err_a","abs_err_b","delta_abs"))
        def rows():
            for sid in sorted(a):
                y, x = a[sid]
                z = b[sid][1]
                ea, eb = abs(x-y), abs(z-y)
                yield sid, y, x, z, ea, eb, eb-ea
        ma, ra, _, _ = regression_metrics(list(a.values()))
        mb, rb, _, _ = regression_metrics(list(b.values()))
        output = write_table(self, parameters, context, feedback, spec, rows())
        if output:
            output.update(DELTA_MAE=mb-ma, DELTA_RMSE=rb-ra, MATCHED=len(a))
        return output
