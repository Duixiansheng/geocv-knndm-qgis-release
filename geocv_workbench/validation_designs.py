"""Group-aware validation designs and matched-input comparison of folds."""
from collections import defaultdict
import heapq
import math
from random import Random

from qgis.PyQt.QtCore import QVariant
from qgis.core import (
    Qgis, QgsFeature, QgsFeatureSink, QgsField, QgsFields, QgsProcessing, QgsProcessingAlgorithm,
    QgsProcessingException, QgsProcessingParameterFeatureSink, QgsProcessingParameterFeatureSource,
    QgsProcessingParameterField, QgsProcessingParameterNumber,
)

from .domain_diagnostics import build_index, distance_ecdf, key_of, nearest, point_of, write_table, quantile
from .fold_workflow import categorical, field_index


def balance_whole_groups(groups, k, rng):
    """Greedy largest-first allocation of units, keeping every unit intact."""
    groups = sorted(groups.items())
    rng.shuffle(groups)
    groups.sort(key=lambda row: -len(row[1]))
    labels = list(range(1, k+1))
    rng.shuffle(labels)
    heap = [(0, order, label) for order,label in enumerate(labels)]
    heapq.heapify(heap)
    assignment = {}
    for g, members in groups:
        load, order, fold = heapq.heappop(heap)
        assignment[g] = fold
        heapq.heappush(heap, (load+len(members), order, fold))
    return assignment


class GroupBalancedFolds(QgsProcessingAlgorithm):
    def name(self): return "group_balanced_folds"
    def displayName(self): return "Group-constrained spatial folds"
    def group(self): return "Fold generation"
    def groupId(self): return "fold_generation"
    def createInstance(self): return GroupBalancedFolds()
    def shortHelpString(self):
        return ("Keep each geographic group or sampling unit whole and balance sample counts "
                "approximately across folds. Choose k equal to the group count for leave-one-group-out. "
                "Largest groups are assigned first; seed controls ties. This does not guarantee "
                "class balance, geographic separation, or an optimal balance.")
    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterFeatureSource("INPUT","Grouped samples"))
        self.addParameter(QgsProcessingParameterField("GROUP","Geographic group ID",parentLayerParameterName="INPUT"))
        self.addParameter(QgsProcessingParameterNumber("K","Fold count",QgsProcessingParameterNumber.Integer,5,False,2,100))
        self.addParameter(QgsProcessingParameterNumber("SEED","Seed",QgsProcessingParameterNumber.Integer,123,False,0,2147483647))
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT","Samples with group_fold",QgsProcessing.TypeVector))
    def processAlgorithm(self, parameters, context, feedback):
        src=self.parameterAsSource(parameters,"INPUT",context)
        if src is None:
            raise QgsProcessingException("Select grouped samples.")
        gi=field_index(self,src,parameters,context,"GROUP")
        k=self.parameterAsInt(parameters,"K",context)
        seed=self.parameterAsInt(parameters,"SEED",context)
        fields=QgsFields(src.fields())
        if "group_fold" in {n.casefold() for n in fields.names()}:
            raise QgsProcessingException("Input already contains group_fold.")
        if not (2<=k<=100 and 0<=seed<=2147483647):
            raise QgsProcessingException("Invalid fold count or seed.")
        fields.append(QgsField("group_fold",QVariant.Int))
        groups=defaultdict(list)
        for f in src.getFeatures():
            if feedback.isCanceled():
                return {}
            groups[categorical(f[gi],"group ID",f.id())].append(f)
        if len(groups)<k:
            raise QgsProcessingException("There are fewer distinct groups than requested folds.")
        design=balance_whole_groups(groups,k,Random(seed))
        sink,out=self.parameterAsSink(parameters,"OUTPUT",context,fields,src.wkbType(),src.sourceCrs())
        if sink is None:
            raise QgsProcessingException("Could not create the fold layer.")
        for g, features in groups.items():
            for f in features:
                if feedback.isCanceled():
                    return {}
                row=QgsFeature(fields)
                if f.hasGeometry():
                    row.setGeometry(f.geometry())
                row.setAttributes(f.attributes()+[design[g]])
                if not sink.addFeature(row,QgsFeatureSink.FastInsert):
                    raise QgsProcessingException(f"Could not write feature {f.id()}.")
        sink.finalize()
        feedback.setProgress(100)
        return {"OUTPUT":out}


class NestedFoldManifest(QgsProcessingAlgorithm):
    def name(self): return "nested_fold_manifest"
    def displayName(self): return "Nested validation manifest"
    def group(self): return "Fold export"
    def groupId(self): return "fold_export"
    def createInstance(self): return NestedFoldManifest()
    def shortHelpString(self):
        return ("For each pre-existing outer fold, split only the outer training rows into "
                "new inner folds for tuning. Outer test rows have null inner_fold. Supply "
                "an optional group to keep sampling units intact both inside and outside; "
                "groups crossing the outer boundary are rejected. Without a group, inner "
                "splits are random by sample and are not spatially separated.")
    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterFeatureSource("INPUT","Samples with outer folds"))
        self.addParameter(QgsProcessingParameterField("OUTER","Outer fold field","knndm_fold","INPUT"))
        self.addParameter(QgsProcessingParameterField("ID","Stable sample ID",parentLayerParameterName="INPUT"))
        self.addParameter(QgsProcessingParameterField("GROUP","Optional independent group",parentLayerParameterName="INPUT",optional=True))
        self.addParameter(QgsProcessingParameterNumber("K","Number of inner folds",QgsProcessingParameterNumber.Integer,3,False,2,100))
        self.addParameter(QgsProcessingParameterNumber("SEED","Seed",QgsProcessingParameterNumber.Integer,123,False,0,2147483647))
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT","Nested validation manifest",QgsProcessing.TypeVector))
    def processAlgorithm(self, parameters, context, feedback):
        src=self.parameterAsSource(parameters,"INPUT",context)
        if src is None:
            raise QgsProcessingException("Select samples with outer folds.")
        ii,oi=(field_index(self,src,parameters,context,param) for param in ("ID","OUTER"))
        gi=field_index(self,src,parameters,context,"GROUP") if self.parameterAsString(parameters,"GROUP",context) else -1
        k=self.parameterAsInt(parameters,"K",context)
        seed=self.parameterAsInt(parameters,"SEED",context)
        if len({ii,oi,gi}) != 3 or not (2<=k<=100 and 0<=seed<=2147483647):
            raise QgsProcessingException("Use distinct input fields and a valid fold count and seed.")
        membership, groups_by_outer, outer_by_group = {},defaultdict(lambda: defaultdict(list)),{}
        for f in src.getFeatures():
            if feedback.isCanceled():
                return {}
            sid=categorical(f[ii],"sample ID",f.id())
            fold=key_of(f[oi],f.id())
            group=categorical(f[gi],"group ID",f.id()) if gi>=0 else sid
            if sid in membership:
                raise QgsProcessingException(f"Duplicate sample ID on feature {f.id()}.")
            if group in outer_by_group and outer_by_group[group]!=fold:
                raise QgsProcessingException("An independent group crosses outer folds; fix outer assignment before nesting.")
            outer_by_group[group]=fold
            membership[sid]=(fold,group)
            groups_by_outer[fold][group].append(sid)
        if len(groups_by_outer)<2 or len(groups_by_outer)*len(membership)>2_000_000:
            raise QgsProcessingException("Use at least two outer folds and at most two million sample × outer fold rows.")
        if len(outer_by_group)-max(map(len, groups_by_outer.values()))<k:
            raise QgsProcessingException("At least one outer training set has fewer independent units than inner folds.")
        spec=[(s,QVariant.String) for s in ("sample_id","outer_fold","outer_role")]
        spec.append(("inner_fold",QVariant.Int))
        ordered=sorted(membership.items())
        def rows():
            for hold in sorted(groups_by_outer):
                if feedback.isCanceled():
                    return
                groups={g:s for fold, members in groups_by_outer.items() if fold!=hold for g,s in members.items()}
                assignment=balance_whole_groups(groups,k,Random(f"{seed}:{hold}"))
                for sid,(outer,group) in ordered:
                    if outer==hold:
                        yield sid,hold,"test",None
                    else:
                        yield sid,hold,"train",assignment[group]
        out=write_table(self,parameters,context,feedback,spec,rows())
        return {} if feedback.isCanceled() else out


class CompareFoldDesigns(QgsProcessingAlgorithm):
    def name(self): return "compare_fold_designs"
    def displayName(self): return "Compare fold designs on one prediction domain"
    def group(self): return "Fold diagnostics"
    def groupId(self): return "fold_diagnostics"
    def createInstance(self): return CompareFoldDesigns()
    def shortHelpString(self):
        return ("Compare W1 distance-distribution mismatch among candidate fold fields on the "
                "same labeled sample geometry and the same prediction points. Reports W1 "
                "in metres, maximum absolute CDF gap (descriptive KS D, not a p-value), "
                "and median separation. Lower W1 means closer distance distributions, "
                "not necessarily better accuracy.")
    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterFeatureSource("INPUT","Training points with candidate fold fields",[QgsProcessing.TypeVectorPoint]))
        self.addParameter(QgsProcessingParameterField("FOLDS","Candidate fold fields (2–10)",parentLayerParameterName="INPUT",allowMultiple=True))
        self.addParameter(QgsProcessingParameterFeatureSource("TARGET","Common prediction domain points",[QgsProcessing.TypeVectorPoint]))
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT","Design comparison",QgsProcessing.TypeVector))
    def processAlgorithm(self, parameters, context, feedback):
        src=self.parameterAsSource(parameters,"INPUT",context)
        target=self.parameterAsSource(parameters,"TARGET",context)
        if src is None or target is None:
            raise QgsProcessingException("Select samples and prediction points.")
        crs=src.sourceCrs()
        if not crs.isValid() or crs.isGeographic() or crs.mapUnits()!=Qgis.DistanceUnit.Meters or crs!=target.sourceCrs():
            raise QgsProcessingException("Use the same valid projected metre CRS for both inputs.")
        names=self.parameterAsFields(parameters,"FOLDS",context)
        if not 2<=len(names)<=10 or len(set(names))!=len(names):
            raise QgsProcessingException("Select 2–10 unique candidate fold fields.")
        indices=[src.fields().indexFromName(n) for n in names]
        if min(indices)<0:
            raise QgsProcessingException("Unknown candidate fold field.")
        all_points,features={},{}
        designs=[defaultdict(list) for n in names]
        for f in src.getFeatures():
            if feedback.isCanceled():
                return {}
            fid=f.id()
            all_points[fid]=point_of(f)
            features[fid]=f
            for field,design in zip(indices,designs):
                design[key_of(f[field],fid)].append(fid)
        if any(len(d)<2 for d in designs) or sum(map(len,designs))*len(features)>2_000_000:
            raise QgsProcessingException("Each design needs at least two nonempty folds, and total fold × sample workloads must not exceed two million.")
        index=build_index(features.values(),feedback)
        if index is None:
            return {}
        pred=[]
        for point in target.getFeatures():
            if feedback.isCanceled():
                return {}
            if len(pred)>=250_000:
                raise QgsProcessingException("Use at most 250,000 prediction points.")
            pred.append(nearest(index,point_of(point),all_points)[0])
        if not pred:
            raise QgsProcessingException("The prediction domain contains no points.")
        pred.sort()
        median_pred=quantile(pred,.5)
        spec=[("design",QVariant.String),("folds",QVariant.Int),("n_train",QVariant.LongLong),("n_target",QVariant.LongLong)]
        spec += [(s,QVariant.Double) for s in ("w1_m","ks_d","median_cv_m","median_pred_m")]
        summary=[]
        for name, design in zip(names,designs):
            cv=[]
            for held, test_ids in design.items():
                i=build_index((features[fid] for fold, ids in design.items() if fold!=held for fid in ids),feedback)
                if i is None:
                    return {}
                for fid in test_ids:
                    if feedback.isCanceled():
                        return {}
                    cv.append(nearest(i,all_points[fid],all_points)[0])
            table=list(distance_ecdf(cv,pred))
            w=math.fsum(r[3] for r in table)
            ks=max(abs(r[1]-r[2]) for r in table)
            summary.append((name,len(design),len(cv),len(pred),w,ks,quantile(sorted(cv),.5),median_pred))
            feedback.setProgress(90*len(summary)/len(names))
        return write_table(self,parameters,context,feedback,spec,sorted(summary,key=lambda r:(r[4],r[0])))
