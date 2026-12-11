"""Practical validation workflow extensions; not part of the paper algorithm."""
from collections import Counter, defaultdict
from random import Random

from qgis.PyQt.QtCore import QVariant
from qgis.core import (
    QgsFeature, QgsFeatureSink, QgsField, QgsFields, QgsProcessing, QgsProcessingAlgorithm,
    QgsProcessingException, QgsProcessingOutputNumber, QgsProcessingParameterFeatureSink,
    QgsProcessingParameterFeatureSource, QgsProcessingParameterField, QgsProcessingParameterNumber,
    QgsVariantUtils,
)

from .domain_diagnostics import key_of, write_table


def field_index(algorithm, source, parameters, context, name):
    idx = source.fields().indexFromName(algorithm.parameterAsString(parameters, name, context))
    if idx < 0:
        raise QgsProcessingException(f"Select a valid {name.lower()} field.")
    return idx


def categorical(value, field, fid):
    if QgsVariantUtils.isNull(value) or not isinstance(value, (str, int)) or not str(value).strip():
        raise QgsProcessingException(f"Feature {fid} requires a nonempty text or integer {field}.")
    return str(value)


class FoldClassCoverage(QgsProcessingAlgorithm):
    def name(self): return "fold_class_coverage"
    def displayName(self): return "Class representation by fold"
    def group(self): return "Fold diagnostics"
    def groupId(self): return "fold_diagnostics"
    def createInstance(self): return FoldClassCoverage()
    def shortHelpString(self):
        return ("Count each class in every test fold and its training complement, including "
                "zero counts. Flag samples whose classes were unseen in training separately "
                "from missing test classes. Intended for labeled classification points or tables; "
                "no resampling or score estimation.")
    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterFeatureSource("INPUT", "Labeled samples with folds"))
        self.addParameter(QgsProcessingParameterField("FOLD", "Fold field", "knndm_fold", "INPUT"))
        self.addParameter(QgsProcessingParameterField("CLASS", "Class field (text or integer)", parentLayerParameterName="INPUT"))
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT", "Fold × class coverage", QgsProcessing.TypeVector))
        self.addOutput(QgsProcessingOutputNumber("UNSEEN_TEST_N", "Test samples whose class is absent from training"))
        self.addOutput(QgsProcessingOutputNumber("NO_TEST_PAIRS", "Fold-class pairs absent from test"))
    def processAlgorithm(self, parameters, context, feedback):
        src = self.parameterAsSource(parameters, "INPUT", context)
        if src is None:
            raise QgsProcessingException("Select a sample layer or table.")
        fi, ci = (field_index(self, src, parameters, context, name) for name in ("FOLD","CLASS"))
        if fi == ci:
            raise QgsProcessingException("Class and fold fields must differ.")
        counts, totals = defaultdict(Counter), Counter()
        for f in src.getFeatures():
            if feedback.isCanceled():
                return {}
            fold = key_of(f[fi], f.id())
            label = categorical(f[ci], "class", f.id())
            counts[fold][label] += 1
            totals[label] += 1
        if len(counts) < 2 or len(totals) < 2:
            raise QgsProcessingException("At least two nonempty folds and two classes are required.")
        if len(counts) * len(totals) > 2_000_000:
            raise QgsProcessingException("The fold × class table exceeds two million rows.")
        spec = [("fold", QVariant.String), ("class_id", QVariant.String), ("n_test", QVariant.LongLong),
                ("n_train", QVariant.LongLong), ("test_pct", QVariant.Double),
                ("train_pct", QVariant.Double), ("coverage", QVariant.String)]
        missing_test = unseen = 0
        def rows():
            nonlocal missing_test, unseen
            n = sum(totals.values())
            for fold, by_class in sorted(counts.items()):
                total_test = sum(by_class.values())
                for label, total in sorted(totals.items()):
                    test = by_class[label]
                    train = total - test
                    missing_test += not test
                    unseen += test if not train else 0
                    status = "no_test" if not test else "no_train" if not train else "both"
                    yield fold, label, test, train, 100*test/total_test, 100*train/(n-total_test), status
        out = write_table(self, parameters, context, feedback, spec, rows())
        if out:
            out.update(UNSEEN_TEST_N=unseen, NO_TEST_PAIRS=missing_test)
        return out


class FoldManifest(QgsProcessingAlgorithm):
    def name(self): return "fold_manifest"
    def displayName(self): return "Training and test split manifest"
    def group(self): return "Fold export"
    def groupId(self): return "fold_export"
    def createInstance(self): return FoldManifest()
    def shortHelpString(self):
        return ("Export an explicit train/test membership table by sample ID for Python or R. "
                "Requires a stable unique text or integer ID for every sample, not transient "
                "feature IDs. For each split, every sample appears once, as test in its "
                "assigned fold and as train in the other folds. Output sample IDs are text "
                "to preserve leading zeros. Up to two million manifest rows.")
    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterFeatureSource("INPUT", "Samples with fold assignments"))
        self.addParameter(QgsProcessingParameterField("FOLD", "Fold field", "knndm_fold", "INPUT"))
        self.addParameter(QgsProcessingParameterField("ID", "Stable unique sample ID", parentLayerParameterName="INPUT"))
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT", "Split manifest", QgsProcessing.TypeVector))
        self.addOutput(QgsProcessingOutputNumber("N_SPLITS", "Number of exported splits"))
        self.addOutput(QgsProcessingOutputNumber("N_ROWS", "Manifest rows"))
    def processAlgorithm(self, parameters, context, feedback):
        src = self.parameterAsSource(parameters, "INPUT", context)
        if src is None:
            raise QgsProcessingException("Select a sample layer or table.")
        fi, ii = (field_index(self, src, parameters, context, name) for name in ("FOLD","ID"))
        if fi == ii:
            raise QgsProcessingException("Sample ID and fold fields must differ.")
        by_id, folds = {}, set()
        for f in src.getFeatures():
            if feedback.isCanceled():
                return {}
            fkey = key_of(f[fi], f.id())
            sid = categorical(f[ii], "sample ID", f.id())
            if sid in by_id:
                raise QgsProcessingException(f"Duplicate sample ID at feature {f.id()}.")
            by_id[sid] = fkey
            folds.add(fkey)
        n = len(by_id) * len(folds)
        if len(folds) < 2 or n > 2_000_000:
            raise QgsProcessingException("Use at least two folds and keep the manifest below two million rows.")
        ordered = sorted(by_id.items())
        rows = ((sid, split, fold, "test" if fold == split else "train")
                for split in sorted(folds) for sid, fold in ordered)
        spec = [(n, QVariant.String) for n in ("sample_id", "split_fold", "held_fold", "role")]
        out = write_table(self, parameters, context, feedback, spec, rows)
        if out:
            out.update(N_SPLITS=len(folds), N_ROWS=n)
        return out


class RandomBaseline(QgsProcessingAlgorithm):
    def name(self): return "random_fold_baseline"
    def displayName(self): return "Seeded random fold baseline"
    def group(self): return "Fold generation"
    def groupId(self): return "fold_generation"
    def createInstance(self): return RandomBaseline()
    def shortHelpString(self):
        return ("Create near-equal random folds for comparison with the paper method. Optionally "
                "spread every class across folds as evenly as its counts permit. Reordering the "
                "input rows does not change assignments for fixed sample IDs and seed. This is "
                "an intentionally non-spatial baseline and does not protect repeated groups.")
    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterFeatureSource("INPUT", "Sample points or features"))
        self.addParameter(QgsProcessingParameterField("ID", "Stable unique sample ID", parentLayerParameterName="INPUT"))
        self.addParameter(QgsProcessingParameterField("CLASS", "Optional stratification class", parentLayerParameterName="INPUT", optional=True))
        self.addParameter(QgsProcessingParameterNumber("K", "Number of folds", QgsProcessingParameterNumber.Integer, 5, False, 2, 100))
        self.addParameter(QgsProcessingParameterNumber("SEED", "Seed", QgsProcessingParameterNumber.Integer, 123, False, 0, 2147483647))
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT", "Samples with random_fold field", QgsProcessing.TypeVector))
    def processAlgorithm(self, parameters, context, feedback):
        src = self.parameterAsSource(parameters, "INPUT", context)
        if src is None:
            raise QgsProcessingException("Select a sample layer or table.")
        ii = field_index(self, src, parameters, context, "ID")
        c = self.parameterAsString(parameters, "CLASS", context)
        ci = field_index(self, src, parameters, context, "CLASS") if c else -1
        k = self.parameterAsInt(parameters, "K", context)
        seed = self.parameterAsInt(parameters, "SEED", context)
        if not (2 <= k <= 100 and 0 <= seed <= 2147483647) or ci == ii:
            raise QgsProcessingException("Invalid fold count, seed, or class field equal to sample ID.")
        fields = QgsFields(src.fields())
        if "random_fold" in {n.casefold() for n in fields.names()}:
            raise QgsProcessingException("Input already has a random_fold field.")
        fields.append(QgsField("random_fold", QVariant.Int))
        by_id, buckets = {}, defaultdict(list)
        for f in src.getFeatures():
            if feedback.isCanceled():
                return {}
            sid = categorical(f[ii], "sample ID", f.id())
            if sid in by_id:
                raise QgsProcessingException(f"Duplicate sample ID at feature {f.id()}.")
            label = categorical(f[ci], "class", f.id()) if ci >= 0 else ""
            by_id[sid] = f
            buckets[label].append(sid)
        if len(by_id) < k:
            raise QgsProcessingException("At least one sample per fold is required.")
        rng, offset, assignments = Random(seed), 0, {}
        fold_order = list(range(1, k+1))
        rng.shuffle(fold_order)
        # Continue the cyclic offset across classes: global and per-class imbalances are <= 1.
        for label in sorted(buckets):
            ids = sorted(buckets[label])
            rng.shuffle(ids)
            assignments.update((sid, fold_order[(offset+j) % k]) for j, sid in enumerate(ids))
            offset = (offset+len(ids)) % k
        sink, dest = self.parameterAsSink(parameters,"OUTPUT",context,fields,src.wkbType(),src.sourceCrs())
        if sink is None:
            raise QgsProcessingException("Could not create output layer.")
        for i, (sid, old) in enumerate(by_id.items(), 1):
            if feedback.isCanceled():
                return {}
            f = QgsFeature(fields)
            if old.hasGeometry():
                f.setGeometry(old.geometry())
            f.setAttributes(old.attributes()+[assignments[sid]])
            if not sink.addFeature(f, QgsFeatureSink.FastInsert):
                raise QgsProcessingException(f"Could not write feature {old.id()}.")
            feedback.setProgress(100*i/len(by_id))
        sink.finalize()
        return {"OUTPUT":dest}
