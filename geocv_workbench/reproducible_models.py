"""A fold-local regression baseline, residual mapping, and dataset fingerprints."""
import hashlib
import json
import math

from qgis.PyQt.QtCore import QVariant
from qgis.core import (
    QgsFeature, QgsFeatureSink, QgsField, QgsFields, QgsProcessing, QgsProcessingAlgorithm,
    QgsProcessingException, QgsProcessingOutputString, QgsProcessingParameterFeatureSink,
    QgsProcessingParameterFeatureSource, QgsProcessingParameterField, QgsProcessingParameterNumber,
    QgsProcessingParameterString, QgsVariantUtils, QgsWkbTypes,
)

from .domain_diagnostics import key_of, point_of, write_table
from .fold_workflow import categorical, field_index
from .oof_evaluation import numeric


def unique_indices(source, names, max_fields):
    indices=[source.fields().indexFromName(n) for n in names]
    if not 1<=len(indices)<=max_fields or min(indices)<0 or len(set(indices))!=len(indices):
        raise QgsProcessingException(f"Select 1–{max_fields} distinct valid fields.")
    return indices


def extended_fields(source, names):
    fields=QgsFields(source.fields())
    if {f.casefold() for f in fields.names()}.intersection(names):
        raise QgsProcessingException("Input already has one or more output field names.")
    for name in names:
        fields.append(QgsField(name,QVariant.Double))
    return fields


def with_attributes(row, fields, extra):
    feature=QgsFeature(fields)
    if row.hasGeometry():
        feature.setGeometry(row.geometry())
    feature.setAttributes(row.attributes()+extra)
    return feature


class RidgeOOFBaseline(QgsProcessingAlgorithm):
    def name(self): return "ridge_oof_baseline"
    def displayName(self): return "Fold-local ridge regression baseline"
    def group(self): return "Prediction evaluation"
    def groupId(self): return "prediction_evaluation"
    def createInstance(self): return RidgeOOFBaseline()
    def shortHelpString(self):
        return ("Fit a separate ridge regression in each supplied training complement and "
                "return one prediction per held-out row. Centre and scale predictors using "
                "training rows only, also centre the target, and leave the intercept unpenalized. "
                "Fixed alpha minimizes training SSE + alpha × sum of squared coefficients "
                "on standardized predictors. Uses the supplied folds, without tuning or spatial "
                "buffering. Do not supply predictors created using held-out responses.")
    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterFeatureSource("INPUT","Samples with fold assignments"))
        for p,label,default in [("ID","Stable sample ID",None),("FOLD","Held-out fold","knndm_fold"),("TARGET","Observed target",None)]:
            self.addParameter(QgsProcessingParameterField(p,label,default,"INPUT",QgsProcessingParameterField.Numeric if p=="TARGET" else QgsProcessingParameterField.Any))
        self.addParameter(QgsProcessingParameterField("FEATURES","Numeric predictors",parentLayerParameterName="INPUT",type=QgsProcessingParameterField.Numeric,allowMultiple=True))
        self.addParameter(QgsProcessingParameterNumber("ALPHA","Ridge penalty (positive)",QgsProcessingParameterNumber.Double,1.0,False,1e-8,1e9))
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT","Held-out predictions",QgsProcessing.TypeVector))
    def processAlgorithm(self, parameters, context, feedback):
        import numpy as np
        src=self.parameterAsSource(parameters,"INPUT",context)
        if src is None:
            raise QgsProcessingException("Select a sample layer or table.")
        ii,fi,yi=(field_index(self,src,parameters,context,k) for k in ("ID","FOLD","TARGET"))
        names=self.parameterAsFields(parameters,"FEATURES",context)
        cols=unique_indices(src,names,64)
        alpha=self.parameterAsDouble(parameters,"ALPHA",context)
        if len({ii,fi,yi})!=3 or set(cols).intersection({ii,fi,yi}) or not 1e-8<=alpha<=1e9:
            raise QgsProcessingException("Predictors must differ from the ID, fold and target fields; alpha must be finite and positive.")
        fields=extended_fields(src,["ridge_pred","ridge_resid"])
        source={}
        for f in src.getFeatures():
            if feedback.isCanceled():
                return {}
            if len(source)>=100_000:
                raise QgsProcessingException("Use at most 100,000 samples for the ridge baseline.")
            sid=categorical(f[ii],"sample ID",f.id())
            if sid in source:
                raise QgsProcessingException("Duplicate sample ID in ridge input.")
            fold=key_of(f[fi],f.id())
            y=numeric(f[yi],"observed target",f.id())
            x=[numeric(f[c],names[j],f.id()) for j,c in enumerate(cols)]
            source[sid]=(fold,y,x,f)
        ordered=[source[sid] for sid in sorted(source)]
        folds=sorted({r[0] for r in ordered})
        if not 2<=len(folds)<=100 or len(ordered)*len(folds)*len(cols)>20_000_000:
            raise QgsProcessingException("Use 2–100 folds and a fold × row × predictor workload below 20 million.")
        labels=np.array([r[0] for r in ordered])
        y=np.array([r[1] for r in ordered],dtype=float)
        x=np.array([r[2] for r in ordered],dtype=float)
        prediction=np.empty(shape=(len(ordered),))
        for step,hold in enumerate(folds,1):
            if feedback.isCanceled():
                return {}
            test=labels==hold
            xt,yt=x[~test],y[~test]
            if len(yt)<2:
                raise QgsProcessingException(f"Fold {hold} has fewer than two training samples.")
            mean,sd=xt.mean(axis=0),xt.std(axis=0)
            active=(sd>0) & np.any(xt!=xt[0,:],axis=0)
            target_mean=yt.mean()
            # Solve an augmented least-squares problem instead of inverting normal equations.
            xx=(xt[:,active]-mean[active])/sd[active]
            d=xx.shape[1]
            if not d:
                prediction[test]=target_mean
            else:
                zz=(x[test][:,active]-mean[active])/sd[active]
                mat=np.vstack([xx,math.sqrt(alpha)*np.eye(d)])
                rhs=np.concatenate([yt-target_mean,np.zeros(d)])
                try:
                    coef=np.linalg.lstsq(mat,rhs,rcond=None)[0]
                except np.linalg.LinAlgError as exc:
                    raise QgsProcessingException(f"Ridge least-squares failed in fold {hold}.") from exc
                prediction[test]=target_mean+zz@coef
            feedback.setProgress(85*step/len(folds))
        if not np.isfinite(prediction).all():
            raise QgsProcessingException("Numerically unusable ridge predictions; check predictor scales and values.")
        sink,out=self.parameterAsSink(parameters,"OUTPUT",context,fields,src.wkbType(),src.sourceCrs())
        if sink is None:
            raise QgsProcessingException("Could not create held-out predictions.")
        for i,(fold,obs,vals,f) in enumerate(ordered):
            if feedback.isCanceled():
                return {}
            pred=float(prediction[i])
            if not sink.addFeature(with_attributes(f,fields,[pred,pred-obs]),QgsFeatureSink.FastInsert):
                raise QgsProcessingException("Could not write a prediction row.")
        sink.finalize()
        feedback.setProgress(100)
        return {"OUTPUT":out}


class SpatialResidualJoin(QgsProcessingAlgorithm):
    def name(self): return "spatial_residual_join"
    def displayName(self): return "Map held-out regression residuals"
    def group(self): return "Prediction evaluation"
    def groupId(self): return "prediction_evaluation"
    def createInstance(self): return SpatialResidualJoin()
    def shortHelpString(self):
        return ("Join a supplied held-out prediction table back to the sample points by "
                "stable ID. Requires identical ID sets and no duplicate or null IDs. "
                "Adds observed, predicted, signed error (prediction minus observed), "
                "and absolute error, without modifying the source points.")
    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterFeatureSource("POINTS","Sample points",[QgsProcessing.TypeVectorPoint]))
        self.addParameter(QgsProcessingParameterField("POINT_ID","ID on point layer",parentLayerParameterName="POINTS"))
        self.addParameter(QgsProcessingParameterFeatureSource("PREDICTIONS","Prediction table"))
        self.addParameter(QgsProcessingParameterField("PRED_ID","ID on prediction table",parentLayerParameterName="PREDICTIONS"))
        self.addParameter(QgsProcessingParameterField("OBS","Observed numeric target",parentLayerParameterName="PREDICTIONS",type=QgsProcessingParameterField.Numeric))
        self.addParameter(QgsProcessingParameterField("PRED","Predicted numeric target",parentLayerParameterName="PREDICTIONS",type=QgsProcessingParameterField.Numeric))
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT","Mapped residuals",QgsProcessing.TypeVectorPoint))
    def processAlgorithm(self, parameters, context, feedback):
        pts=self.parameterAsSource(parameters,"POINTS",context)
        res=self.parameterAsSource(parameters,"PREDICTIONS",context)
        if pts is None or res is None or not pts.sourceCrs().isValid():
            raise QgsProcessingException("Select valid sample points and a prediction table.")
        pi=field_index(self,pts,parameters,context,"POINT_ID")
        ii,oi,yi=(field_index(self,res,parameters,context,k) for k in ("PRED_ID","OBS","PRED"))
        if len({ii,oi,yi})!=3:
            raise QgsProcessingException("Select distinct prediction ID, observed, and predicted fields.")
        fields=extended_fields(pts,["oof_obs","oof_pred","oof_resid","oof_abs"])
        by_id={}
        for f in res.getFeatures():
            if feedback.isCanceled():
                return {}
            sid=categorical(f[ii],"prediction ID",f.id())
            if sid in by_id:
                raise QgsProcessingException("Duplicate prediction ID.")
            o=numeric(f[oi],"observed target",f.id())
            p=numeric(f[yi],"predicted target",f.id())
            by_id[sid]=(o,p,p-o,abs(p-o))
        points={}
        for f in pts.getFeatures():
            if feedback.isCanceled():
                return {}
            sid=categorical(f[pi],"point ID",f.id())
            if sid in points:
                raise QgsProcessingException("Duplicate point ID.")
            point_of(f)
            points[sid]=f
        if not points or points.keys()!=by_id.keys():
            raise QgsProcessingException(f"Point and prediction IDs must be identical and nonempty (point-only {len(points.keys()-by_id.keys())}; prediction-only {len(by_id.keys()-points.keys())}).")
        sink,out=self.parameterAsSink(parameters,"OUTPUT",context,fields,pts.wkbType(),pts.sourceCrs())
        if sink is None:
            raise QgsProcessingException("Could not create a residual layer.")
        for i,(sid,f) in enumerate(points.items(),1):
            if feedback.isCanceled():
                return {}
            if not sink.addFeature(with_attributes(f,fields,list(by_id[sid])),QgsFeatureSink.FastInsert):
                raise QgsProcessingException("Could not write a mapped residual.")
            feedback.setProgress(100*i/len(points))
        sink.finalize()
        return {"OUTPUT":out}


def canonical_value(value):
    if QgsVariantUtils.isNull(value):
        return None
    if isinstance(value,(bool,int,str)):
        return value
    if isinstance(value,float) and math.isfinite(value):
        return {"float_hex": value.hex()}
    raise QgsProcessingException("Fingerprint attributes must be text, finite numbers, booleans, or null.")


def canon_json(value):
    return json.dumps(value,ensure_ascii=False,separators=(",",":"),sort_keys=True,allow_nan=False)


class ValidationFingerprint(QgsProcessingAlgorithm):
    def name(self): return "validation_fingerprint"
    def displayName(self): return "Fingerprint spatial validation inputs"
    def group(self): return "Fold export"
    def groupId(self): return "fold_export"
    def createInstance(self): return ValidationFingerprint()
    def shortHelpString(self):
        return ("Compute SHA-256 of stable sample IDs, exact two-dimensional coordinates, "
                "CRS WKT, selected attribute fields and user-supplied settings JSON. Identical "
                "inputs and settings give the same hash after row reordering; differences "
                "flag that runs are not exact repeats. Include fold and label fields explicitly. "
                "This is not a full QGIS project backup and does not verify omitted fields.")
    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterFeatureSource("INPUT","2D sample points",[QgsProcessing.TypeVectorPoint]))
        self.addParameter(QgsProcessingParameterField("ID","Stable sample ID",parentLayerParameterName="INPUT"))
        self.addParameter(QgsProcessingParameterField("FIELDS","Attributes to include",parentLayerParameterName="INPUT",allowMultiple=True))
        self.addParameter(QgsProcessingParameterString("SETTINGS","Run settings as a JSON object","{}"))
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT","Fingerprint receipt",QgsProcessing.TypeVector))
        self.addOutput(QgsProcessingOutputString("SHA256","Validation-input SHA-256"))
    def processAlgorithm(self, parameters, context, feedback):
        src=self.parameterAsSource(parameters,"INPUT",context)
        if src is None or not src.sourceCrs().isValid():
            raise QgsProcessingException("Select a point layer with a valid CRS.")
        ii=field_index(self,src,parameters,context,"ID")
        names=sorted(self.parameterAsFields(parameters,"FIELDS",context))
        cols=unique_indices(src,names,64)
        text=self.parameterAsString(parameters,"SETTINGS",context)
        try:
            settings=json.loads(text)
            settings_text=canon_json(settings)
        except (ValueError,TypeError,RecursionError) as exc:
            raise QgsProcessingException("Settings must be valid finite JSON.") from exc
        if not isinstance(settings,dict) or len(text)>16384:
            raise QgsProcessingException("Provide a JSON object of no more than 16,384 characters.")
        rows={}
        for f in src.getFeatures():
            if feedback.isCanceled():
                return {}
            if len(rows)>=250_000:
                raise QgsProcessingException("Use at most 250,000 sample points.")
            sid=categorical(f[ii],"sample ID",f.id())
            if sid in rows:
                raise QgsProcessingException("Duplicate input sample ID.")
            if QgsWkbTypes.hasZ(f.geometry().wkbType()) or QgsWkbTypes.hasM(f.geometry().wkbType()):
                raise QgsProcessingException("Only two-dimensional geometry is covered by this fingerprint.")
            pos=point_of(f)
            rows[sid]=[sid,pos.x().hex(),pos.y().hex(),[canonical_value(f[c]) for c in cols]]
        if not rows:
            raise QgsProcessingException("The sample layer is empty.")
        header={"format":"geocv-validation-v1","crs_wkt":src.sourceCrs().toWkt(),
                "attributes":[(n,src.fields()[c].typeName()) for n,c in zip(names,cols)],
                "id_field":src.fields()[ii].name(),"settings":settings}
        h=hashlib.sha256()
        h.update((canon_json(header)+"\n").encode("utf-8"))
        for k in sorted(rows):
            if feedback.isCanceled():
                return {}
            h.update((canon_json(rows[k])+"\n").encode("utf-8"))
        digest=h.hexdigest()
        spec=[("format",QVariant.String),("sha256",QVariant.String),("n_rows",QVariant.LongLong),
              ("crs_id",QVariant.String),("id_field",QVariant.String),("fields_json",QVariant.String),("settings_json",QVariant.String)]
        row=header["format"],digest,len(rows),src.sourceCrs().authid(),header["id_field"],canon_json(header["attributes"]),settings_text
        out=write_table(self,parameters,context,feedback,spec,[row])
        if out:
            out["SHA256"]=digest
        return out
