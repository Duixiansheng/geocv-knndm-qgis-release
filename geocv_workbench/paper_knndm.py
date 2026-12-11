"""QGIS entry point for CAST 1.2.0, the reference of Linnenbrink et al. (2024)."""
import csv
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from qgis.PyQt.QtCore import QVariant
from qgis.core import (
    Qgis, QgsFeature, QgsFeatureSink, QgsField, QgsFields, QgsProcessing, QgsProcessingAlgorithm,
    QgsProcessingException, QgsProcessingOutputNumber, QgsProcessingParameterEnum,
    QgsProcessingParameterFeatureSink, QgsProcessingParameterFeatureSource,
    QgsProcessingParameterNumber, QgsProcessingParameterString,
)


class KnndmReference(QgsProcessingAlgorithm):
    def name(self): return "knndm_cast"
    def displayName(self): return "kNNDM spatial folds (paper reference, CAST 1.2.0)"
    def group(self): return "Paper algorithms"
    def groupId(self): return "paper_algorithms"
    def createInstance(self): return KnndmReference()
    def shortHelpString(self):
        return ("Runs the authors' full CAST 1.2.0 kNNDM fold assignment, not the nearest-distance helper. "
                "Provide single training and prediction points in the same projected metre CRS and an "
                "R installation containing CAST 1.2.0 plus sf. Sets an explicit R seed. Returns the CAST "
                "test-fold IDs (each row belongs to one test fold) and selected W. "
                "The 1.2.0 implementation is distributed separately; nothing is installed by this tool.")
    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterFeatureSource("TRAIN", "Training point layer", [QgsProcessing.TypeVectorPoint]))
        self.addParameter(QgsProcessingParameterFeatureSource("TARGET", "Prediction point layer", [QgsProcessing.TypeVectorPoint]))
        self.addParameter(QgsProcessingParameterString("RSCRIPT", "Rscript executable (blank = PATH)", optional=True))
        self.addParameter(QgsProcessingParameterNumber("K", "Fold count", QgsProcessingParameterNumber.Integer, 5, False, 2, 100))
        self.addParameter(QgsProcessingParameterNumber("MAXP", "Maximum fold fraction (strictly above 1/k)", QgsProcessingParameterNumber.Double, 0.5, False, 0.01, 0.99))
        self.addParameter(QgsProcessingParameterNumber("SEED", "R seed", QgsProcessingParameterNumber.Integer, 123, False, 0, 2147483647))
        self.addParameter(QgsProcessingParameterEnum("CLUSTERING", "CAST clustering", ["hierarchical", "kmeans"], False, 0))
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT","Training points with CAST folds",QgsProcessing.TypeVectorPoint))
        self.addOutput(QgsProcessingOutputNumber("W","CAST Wasserstein statistic"))

    def processAlgorithm(self, parameters, context, feedback):
        train = self.parameterAsSource(parameters,"TRAIN",context)
        target = self.parameterAsSource(parameters,"TARGET",context)
        path = self.parameterAsString(parameters,"RSCRIPT",context).strip()
        rscript = shutil.which(path or "Rscript")
        k = self.parameterAsInt(parameters,"K",context)
        maxp = self.parameterAsDouble(parameters,"MAXP",context)
        if not 2 <= k <= 100 or not 1/k < maxp < 1:
            raise QgsProcessingException("Maximum fold fraction must be strictly between 1/k and 1. For 2 folds, choose a value above 0.5.")
        seed = self.parameterAsInt(parameters,"SEED",context)
        clustering = ("hierarchical","kmeans")[self.parameterAsEnum(parameters,"CLUSTERING",context)]
        if not rscript: raise QgsProcessingException("Rscript not found; configure the executable containing CAST 1.2.0.")
        if train is None or target is None: raise QgsProcessingException("Select training and prediction layers.")
        crs = train.sourceCrs()
        if not crs.isValid() or crs.isGeographic() or crs.mapUnits()!=Qgis.DistanceUnit.Meters or crs!=target.sourceCrs():
            raise QgsProcessingException("Both layers must use the same projected metre CRS.")
        fields = QgsFields(train.fields())
        if any(x.casefold()=="knndm_fold" for x in fields.names()):
            raise QgsProcessingException("The training layer already contains knndm_fold.")
        fields.append(QgsField("knndm_fold",QVariant.Int))

        with tempfile.TemporaryDirectory(prefix="geocv-knndm-") as d:
            d=Path(d)
            def write_layer(src, filename, save=False):
                kept=[]; total=0
                with (d/filename).open("w",encoding="utf-8",newline="") as file:
                    w=csv.writer(file); w.writerow(("x","y"))
                    for f in src.getFeatures():
                        if feedback.isCanceled(): return None,0
                        g=f.geometry()
                        if g.isEmpty() or g.isMultipart(): raise QgsProcessingException(f"Feature {f.id()} is not a single point.")
                        p=g.asPoint()
                        if not all(map(math.isfinite,(p.x(),p.y()))): raise QgsProcessingException("A point has invalid coordinates.")
                        w.writerow((p.x(),p.y())); total+=1
                        if save: kept.append(f)
                return kept,total
            saved,n=write_layer(train,"train.csv",True)
            _,m=write_layer(target,"target.csv")
            if feedback.isCanceled(): return {}
            if n<=k or m<2:
                raise QgsProcessingException("Need more training points than folds and at least two prediction points.")
            if n>5000 or m>100000:
                raise QgsProcessingException("This pilot is bounded to 5,000 training and 100,000 prediction points.")
            (d/"crs.wkt").write_text(crs.toWkt(),encoding="utf-8")
            cmd=[rscript,"--vanilla",str(Path(__file__).with_name("cast_knndm.R")),
                 str(d/"train.csv"),str(d/"target.csv"),str(d/"crs.wkt"),str(k),str(seed),
                 clustering,str(d/"folds.csv"),str(d/"w.txt"),str(maxp)]
            feedback.pushInfo("Running the author reference CAST 1.2.0. Results will be validated before export.")
            try:
                with (d/"cast.log").open("wb") as log:
                    child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
                    try:
                        until=time.monotonic()+600
                        while child.poll() is None:
                            if feedback.isCanceled(): return {}
                            if time.monotonic()>until: raise QgsProcessingException("CAST exceeded the 10-minute pilot limit.")
                            time.sleep(0.15)
                        code=child.returncode
                    finally:
                        if child.poll() is None:
                            child.terminate()
                            try: child.wait(timeout=3)
                            except subprocess.TimeoutExpired: child.kill(); child.wait()
            except OSError as exc:
                raise QgsProcessingException(f"Could not start Rscript: {exc}") from exc
            if code:
                message=(d/"cast.log").read_text(encoding="utf-8",errors="replace").strip()
                raise QgsProcessingException("CAST execution failed: "+message[-1300:])
            try:
                with (d/"folds.csv").open(encoding="utf-8",newline="") as f:
                    pairs=[(int(x["row"]),int(x["fold"])) for x in csv.DictReader(f)]
                score=float((d/"w.txt").read_text().strip())
                if [p[0] for p in pairs]!=list(range(1,n+1)) or set(p[1] for p in pairs)!=set(range(1,k+1)) or not math.isfinite(score) or score<0:
                    raise ValueError("Invalid fold partition or distance statistic.")
            except (OSError,ValueError,KeyError) as exc:
                raise QgsProcessingException("Invalid output from CAST: "+str(exc)) from exc
            sink,dest=self.parameterAsSink(parameters,"OUTPUT",context,fields,train.wkbType(),crs)
            if sink is None: raise QgsProcessingException("Could not create output.")
            for j,old in enumerate(saved):
                if feedback.isCanceled(): return {}
                feat=QgsFeature(fields)
                feat.setGeometry(old.geometry())
                feat.setAttributes(old.attributes()+[pairs[j][1]])
                if not sink.addFeature(feat,QgsFeatureSink.FastInsert):
                    raise QgsProcessingException(f"Could not save feature {old.id()}.")
            sink.finalize()
            feedback.setProgress(100)
            feedback.pushInfo(f"CAST 1.2.0, k={k}, seed={seed}, W={score:.10g}")
            return {"OUTPUT":dest,"W":score}
