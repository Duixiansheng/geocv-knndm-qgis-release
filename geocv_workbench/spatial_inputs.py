"""Spatial input preparation and distance-buffered split extensions."""
from collections import defaultdict
import math
from pathlib import Path
from random import Random

from qgis.PyQt.QtCore import QVariant
from qgis.core import (
    Qgis, QgsCoordinateReferenceSystem, QgsFeature, QgsFeatureSink, QgsField, QgsFields,
    QgsGeometry, QgsPointXY, QgsProcessing, QgsProcessingAlgorithm, QgsProcessingException,
    QgsProcessingOutputNumber, QgsProcessingParameterFeatureSink, QgsProcessingParameterFeatureSource,
    QgsProcessingParameterField, QgsProcessingParameterNumber, QgsProcessingParameterRasterLayer,
    QgsSpatialIndex, QgsWkbTypes,
)

from .domain_diagnostics import build_index, key_of, nearest, point_of, write_table
from .fold_workflow import categorical, field_index


class RasterDomainPoints(QgsProcessingAlgorithm):
    def name(self): return "raster_domain_points"
    def displayName(self): return "Sample prediction points from valid raster cells"
    def group(self): return "Spatial input preparation"
    def groupId(self): return "spatial_inputs"
    def createInstance(self): return RasterDomainPoints()
    def shortHelpString(self):
        return ("Sample pixel centres uniformly without replacement from valid cells in one "
                "band of a local GeoTIFF. The band mask, NoData and nonfinite cells are "
                "excluded. Uses the complete affine transform, including skew or rotation. "
                "This samples cells rather than equal land area in a geographic raster. "
                "To use metric kNNDM, reproject points to the training layer's projected "
                "metre CRS. Supports up to 25 million input cells and 100,000 output points.")
    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterRasterLayer("RASTER","Local GeoTIFF"))
        self.addParameter(QgsProcessingParameterNumber("BAND","Band",QgsProcessingParameterNumber.Integer,1,False,1))
        self.addParameter(QgsProcessingParameterNumber("N","Number of points",QgsProcessingParameterNumber.Integer,1000,False,1,100000))
        self.addParameter(QgsProcessingParameterNumber("SEED","Seed",QgsProcessingParameterNumber.Integer,123,False,0,2147483647))
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT","Prediction points",QgsProcessing.TypeVectorPoint))
        self.addOutput(QgsProcessingOutputNumber("VALID_CELLS","Valid cells scanned"))
    def processAlgorithm(self, parameters, context, feedback):
        import numpy as np
        from osgeo import gdal
        raster = self.parameterAsRasterLayer(parameters,"RASTER",context)
        if raster is None or not Path(raster.source()).is_file():
            raise QgsProcessingException("Select a local GeoTIFF file, not a virtual or web raster.")
        band = self.parameterAsInt(parameters,"BAND",context)
        n = self.parameterAsInt(parameters,"N",context)
        seed = self.parameterAsInt(parameters,"SEED",context)
        if not (1 <= n <= 100000 and 0 <= seed <= 2147483647):
            raise QgsProcessingException("Invalid point count or seed.")
        try:
            ds = gdal.OpenEx(raster.source(),gdal.OF_RASTER|gdal.OF_READONLY,allowed_drivers=["GTiff"])
        except RuntimeError as exc:
            raise QgsProcessingException("Could not open a local GeoTIFF.") from exc
        if ds is None or not 1 <= band <= ds.RasterCount:
            raise QgsProcessingException("Select a local GeoTIFF and an existing band.")
        transform = ds.GetGeoTransform(can_return_null=True)
        crs = QgsCoordinateReferenceSystem()
        if (transform is None or not all(math.isfinite(v) for v in transform)
                or transform[1]*transform[5] == transform[2]*transform[4]
                or not crs.createFromWkt(ds.GetProjection())):
            raise QgsProcessingException("The GeoTIFF needs a valid native CRS and affine transform.")
        w,h = ds.RasterXSize,ds.RasterYSize
        if w*h > 25_000_000:
            raise QgsProcessingException("Input exceeds 25 million cells. Crop the analysis domain first.")
        b = ds.GetRasterBand(band)
        if gdal.DataTypeIsComplex(b.DataType):
            raise QgsProcessingException("Complex-valued bands are not supported.")
        mask, nodata = b.GetMaskBand(), b.GetNoDataValue()
        # Keep exact NoData sentinel for integer bands above double precision.
        if b.DataType == gdal.GDT_Int64:
            nodata = b.GetNoDataValueAsInt64()
        elif b.DataType == gdal.GDT_UInt64:
            nodata = b.GetNoDataValueAsUInt64()
        rng, sample, count, processed = Random(seed), [], 0, 0
        for y in range(0,h,512):
            for x in range(0,w,512):
                if feedback.isCanceled():
                    return {}
                tw,th = min(w-x,512),min(h-y,512)
                vals, m = b.ReadAsArray(x,y,tw,th),mask.ReadAsArray(x,y,tw,th)
                if vals is None or m is None:
                    raise QgsProcessingException("Could not read a raster band or validity mask.")
                valid = np.isfinite(vals) & (m != 0)
                if nodata is not None and math.isfinite(nodata):
                    valid &= vals != nodata
                for yy,xx in zip(*np.nonzero(valid)):
                    count += 1
                    if count <= n:
                        sample.append((int(y+yy),int(x+xx)))
                    else:
                        pick = rng.randrange(count)
                        if pick < n:
                            sample[pick] = int(y+yy),int(x+xx)
                processed += tw*th
                feedback.setProgress(90*processed/(w*h))
        if count < n:
            raise QgsProcessingException(f"Requested {n} points but found only {count} valid cells.")
        fields = QgsFields()
        for key,typ in (("cell_id",QVariant.String),("raster_row",QVariant.Int),("raster_col",QVariant.Int)):
            fields.append(QgsField(key,typ))
        dest,out = self.parameterAsSink(parameters,"OUTPUT",context,fields,QgsWkbTypes.Point,crs)
        if dest is None:
            raise QgsProcessingException("Could not create the prediction point layer.")
        for row,col in sorted(sample):
            if feedback.isCanceled():
                return {}
            x,y = gdal.ApplyGeoTransform(transform,col+.5,row+.5)
            if not math.isfinite(x) or not math.isfinite(y):
                raise QgsProcessingException("A sampled pixel centre has nonfinite coordinates.")
            f = QgsFeature(fields)
            f.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(x,y)))
            f.setAttributes([f"{row}:{col}",row,col])
            if not dest.addFeature(f,QgsFeatureSink.FastInsert):
                raise QgsProcessingException("Could not write a sampled centre.")
        dest.finalize()
        feedback.setProgress(100)
        return {"OUTPUT":out,"VALID_CELLS":count}


class PolygonSampleGroups(QgsProcessingAlgorithm):
    def name(self): return "polygon_sample_groups"
    def displayName(self): return "Assign sample groups from polygons"
    def group(self): return "Spatial input preparation"
    def groupId(self): return "spatial_inputs"
    def createInstance(self): return PolygonSampleGroups()
    def shortHelpString(self):
        return ("Assign a regional grouping ID to samples that intersect exactly one polygon "
                "feature. Mark inside, boundary, outside and overlap separately; overlapping "
                "or uncovered points receive a null group, even if intersecting polygons "
                "happen to share a label. Does not generate folds. Both layers must share a CRS.")
    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterFeatureSource("POINTS","Sample points",[QgsProcessing.TypeVectorPoint]))
        self.addParameter(QgsProcessingParameterFeatureSource("POLYGONS","Grouping polygons",[QgsProcessing.TypeVectorPolygon]))
        self.addParameter(QgsProcessingParameterField("GROUP","Polygon group ID",parentLayerParameterName="POLYGONS"))
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT","Points with group diagnostics",QgsProcessing.TypeVectorPoint))
        self.addOutput(QgsProcessingOutputNumber("UNASSIGNED","Points without a unique polygon"))
    def processAlgorithm(self, parameters, context, feedback):
        src = self.parameterAsSource(parameters,"POINTS",context)
        ref = self.parameterAsSource(parameters,"POLYGONS",context)
        if src is None or ref is None or not src.sourceCrs().isValid() or src.sourceCrs()!=ref.sourceCrs():
            raise QgsProcessingException("Select points and polygons with the same valid CRS.")
        gi = field_index(self,ref,parameters,context,"GROUP")
        fields = QgsFields(src.fields())
        if {x.casefold() for x in fields.names()} & {"geo_group","group_flag","match_n"}:
            raise QgsProcessingException("Input already has polygon group output fields.")
        for name,typ in [("geo_group",QVariant.String),("group_flag",QVariant.String),("match_n",QVariant.Int)]:
            fields.append(QgsField(name,typ))
        index = QgsSpatialIndex()
        polygon = {}
        for f in ref.getFeatures():
            if feedback.isCanceled():
                return {}
            g = f.geometry()
            if g.isNull() or g.isEmpty() or g.type()!=QgsWkbTypes.PolygonGeometry or not g.isGeosValid():
                raise QgsProcessingException(f"Invalid grouping polygon {f.id()}; fix geometries first.")
            polygon[f.id()] = (g,categorical(f[gi],"group ID",f.id()))
            if not index.addFeature(f):
                raise QgsProcessingException("Could not index polygons.")
        if not polygon:
            raise QgsProcessingException("The grouping polygon layer is empty.")
        sink,out = self.parameterAsSink(parameters,"OUTPUT",context,fields,src.wkbType(),src.sourceCrs())
        if sink is None:
            raise QgsProcessingException("Could not create the grouped point layer.")
        unassigned,n = 0,src.featureCount()
        for i,f in enumerate(src.getFeatures(),1):
            if feedback.isCanceled():
                return {}
            point_of(f)
            g=f.geometry()
            matches = [polygon[j] for j in index.intersects(g.boundingBox()) if polygon[j][0].intersects(g)]
            group=None
            if len(matches)==1:
                poly,group = matches[0]
                flag = "inside" if poly.contains(g) else "boundary"
            else:
                flag = "overlap" if matches else "outside"
                unassigned += 1
            new=QgsFeature(fields)
            new.setGeometry(g)
            new.setAttributes(f.attributes()+[group,flag,len(matches)])
            if not sink.addFeature(new,QgsFeatureSink.FastInsert):
                raise QgsProcessingException(f"Could not write feature {f.id()}.")
            if n > 0:
                feedback.setProgress(100*i/n)
        sink.finalize()
        feedback.setProgress(100)
        return {"OUTPUT":out,"UNASSIGNED":unassigned}


class BufferedSplitManifest(QgsProcessingAlgorithm):
    def name(self): return "buffered_split_manifest"
    def displayName(self): return "Buffer training sets around held-out points"
    def group(self): return "Fold export"
    def groupId(self): return "fold_export"
    def createInstance(self): return BufferedSplitManifest()
    def shortHelpString(self):
        return ("For each split, start from the current fold assignment; exclude a would-be "
                "training sample if its nearest held-out point is strictly closer than the "
                "buffer in planar metres. Exactly on the boundary stays in train. The "
                "manifest retains a named role for every sample and split and does not "
                "modify the input. Splits left without training samples are reported, not "
                "silently dropped. Use an appropriate projected metre CRS.")
    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterFeatureSource("POINTS","Sample points",[QgsProcessing.TypeVectorPoint]))
        self.addParameter(QgsProcessingParameterField("FOLD","Held-out fold","knndm_fold","POINTS"))
        self.addParameter(QgsProcessingParameterField("ID","Stable unique sample ID",parentLayerParameterName="POINTS"))
        self.addParameter(QgsProcessingParameterNumber("BUFFER","Strict exclusion distance (m)",QgsProcessingParameterNumber.Double,100,False,0))
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT","Buffered training and test manifest",QgsProcessing.TypeVector))
        self.addOutput(QgsProcessingOutputNumber("NO_TRAIN","Splits with no remaining training samples"))
        self.addOutput(QgsProcessingOutputNumber("EXCLUDED","Excluded sample × split pairs"))
    def processAlgorithm(self, parameters, context, feedback):
        src = self.parameterAsSource(parameters,"POINTS",context)
        if src is None:
            raise QgsProcessingException("Select a sample point layer.")
        crs = src.sourceCrs()
        if not crs.isValid() or crs.isGeographic() or crs.mapUnits()!=Qgis.DistanceUnit.Meters:
            raise QgsProcessingException("Use an appropriate projected metre CRS.")
        fi,ii = [field_index(self,src,parameters,context,k) for k in ("FOLD","ID")]
        cutoff = self.parameterAsDouble(parameters,"BUFFER",context)
        if fi==ii or not math.isfinite(cutoff) or cutoff<0:
            raise QgsProcessingException("Use distinct fold and ID fields and a nonnegative finite buffer.")
        by_fold,by_id,coords = defaultdict(list),{},{}
        for f in src.getFeatures():
            if feedback.isCanceled():
                return {}
            sid = categorical(f[ii],"sample ID",f.id())
            fold = key_of(f[fi],f.id())
            if sid in by_id:
                raise QgsProcessingException(f"Duplicate sample ID on feature {f.id()}.")
            coords[f.id()] = point_of(f)
            by_fold[fold].append(f)
            by_id[sid] = (fold,f.id())
        if len(by_fold)<2 or len(by_fold)*len(by_id)>2_000_000:
            raise QgsProcessingException("Use at least two folds and at most two million sample × split rows.")
        spec = [(s,QVariant.String) for s in ("sample_id","split_fold","held_fold","role")]
        spec.append(("near_test_m",QVariant.Double))
        excluded=no_train=0
        ordered=sorted(by_id.items())
        def rows():
            nonlocal excluded,no_train
            for held,test in sorted(by_fold.items()):
                index=build_index(test,feedback)
                if index is None:
                    return
                train=0
                for sid,(fold,fid) in ordered:
                    if feedback.isCanceled():
                        return
                    if fold==held:
                        yield sid,held,fold,"test",None
                        continue
                    distance,_ = nearest(index,coords[fid],coords)
                    role = "excluded" if distance<cutoff else "train"
                    excluded += role=="excluded"
                    train += role=="train"
                    yield sid,held,fold,role,distance
                no_train += not train
        outputs=write_table(self,parameters,context,feedback,spec,rows())
        if feedback.isCanceled():
            return {}
        if outputs:
            if no_train:
                feedback.pushWarning(f"{no_train} splits have no remaining training samples.")
            outputs.update(NO_TRAIN=no_train,EXCLUDED=excluded)
        return outputs
