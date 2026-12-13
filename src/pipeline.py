"""Train FT-Transformer, XGBoost, and a leakage-aware stacking ensemble."""
from pathlib import Path
import json, warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, classification_report,
                             confusion_matrix, brier_score_loss)
from xgboost import XGBClassifier
from .data_utils import load_data, clean_data
from .ft_transformer import FTTransformerClassifier

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results'; MODELS=ROOT/'models'; REPORTS=ROOT/'reports'


def build_xgb_pipeline(X, fast=False, seed=42):
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    transformers=[]
    if numeric:
        transformers.append(('num', Pipeline([('imputer',SimpleImputer(strategy='median'))]), numeric))
    if categorical:
        transformers.append(('cat', Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),
                                               ('onehot',OneHotEncoder(handle_unknown='ignore'))]), categorical))
    prep=ColumnTransformer(transformers, remainder='drop')
    model=XGBClassifier(n_estimators=100 if fast else 220, max_depth=3 if fast else 4,
                        learning_rate=0.06, subsample=0.85, colsample_bytree=0.85,
                        reg_lambda=1.5, objective='binary:logistic', eval_metric='logloss',
                        random_state=seed, n_jobs=4, tree_method='hist')
    return Pipeline([('preprocess',prep),('model',model)])


def metrics_for(y, p, threshold=0.5):
    pred=(np.asarray(p)>=threshold).astype(int); y=np.asarray(y).astype(int)
    out={'accuracy':float(accuracy_score(y,pred)),
         'precision':float(precision_score(y,pred,zero_division=0)),
         'recall':float(recall_score(y,pred,zero_division=0)),
         'f1':float(f1_score(y,pred,zero_division=0)),
         'roc_auc':float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
         'pr_auc':float(average_precision_score(y,p)) if len(np.unique(y))==2 else None,
         'brier_score':float(brier_score_loss(y,p)),
         'threshold':float(threshold)}
    return out, pred


def save_eda(df, target):
    RESULTS.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6,4)); df[target].value_counts().sort_index().plot(kind='bar'); plt.title('Customer churn distribution'); plt.xlabel('Churn label (0=no, 1=yes)'); plt.ylabel('Customers'); plt.tight_layout()
    plt.savefig(RESULTS/'churn_distribution.png', dpi=150); plt.close()
    if 'Contract' in df.columns:
        churn_rate=df.groupby('Contract', observed=False)[target].mean().sort_values(ascending=False)
        plt.figure(figsize=(7,4)); churn_rate.plot(kind='bar'); plt.ylabel('Churn rate'); plt.title('Observed churn rate by contract'); plt.tight_layout()
        plt.savefig(RESULTS/'churn_by_contract.png', dpi=150); plt.close()


def _fit_ft(X,y,epochs,seed):
    return FTTransformerClassifier(epochs=epochs, batch_size=128, learning_rate=1e-3,
                                   d_model=32, n_heads=4, n_layers=2,
                                   random_state=seed, verbose=False).fit(X,y)


def run_training(input_path=None, target='Churn', fast=False):
    for folder in (RESULTS, MODELS, REPORTS): folder.mkdir(parents=True, exist_ok=True)
    raw, source=load_data(input_path)
    df=clean_data(raw,target=target)
    save_eda(df,target)
    # Drop target and obvious identifier; never use identifiers as predictive features.
    drop_cols=[target]+[c for c in df.columns if str(c).lower() in {'customerid','customer_id','id'}]
    X=df.drop(columns=drop_cols, errors='ignore').copy(); y=df[target].astype(int).to_numpy()
    if X.shape[1] == 0: raise ValueError('No usable features remain after dropping target and identifiers.')
    X_train, X_test, y_train, y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    folds=3 if fast else 3
    epochs=4 if fast else 10
    cv=StratifiedKFold(n_splits=folds,shuffle=True,random_state=42)
    oof=np.zeros((len(X_train),2),dtype=float)
    print(f"Dataset: {source}; rows={len(df)}, features={X.shape[1]}, churn rate={y.mean():.3f}")
    print(f"Generating {folds}-fold out-of-fold predictions for stacking...")
    for fold,(tr,va) in enumerate(cv.split(X_train,y_train),start=1):
        print(f"  Fold {fold}/{folds}: fit XGBoost and FT-Transformer")
        xgb_fold=build_xgb_pipeline(X_train.iloc[tr],fast=fast,seed=100+fold)
        xgb_fold.fit(X_train.iloc[tr],y_train[tr])
        p_xgb=xgb_fold.predict_proba(X_train.iloc[va])[:,1]
        ft_fold=_fit_ft(X_train.iloc[tr],y_train[tr],epochs=epochs,seed=200+fold)
        p_ft=ft_fold.predict_proba(X_train.iloc[va])[:,1]
        oof[va,0]=p_ft; oof[va,1]=p_xgb
    meta=LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42)
    meta.fit(oof,y_train)
    print('Fitting final base models on the full training split...')
    xgb=build_xgb_pipeline(X_train,fast=fast,seed=42); xgb.fit(X_train,y_train)
    ft=_fit_ft(X_train,y_train,epochs=epochs,seed=42)
    p_ft=ft.predict_proba(X_test)[:,1]
    p_xgb=xgb.predict_proba(X_test)[:,1]
    p_stack=meta.predict_proba(np.column_stack([p_ft,p_xgb]))[:,1]
    probabilities={'FT-Transformer':p_ft,'XGBoost':p_xgb,'Stacking Ensemble':p_stack}
    metrics={}; reports=[]
    y_test_series=pd.Series(y_test,name='actual_churn')
    pred_df=pd.DataFrame({'actual_churn':y_test})
    for name,prob in probabilities.items():
        m,pred=metrics_for(y_test,prob)
        metrics[name]=m
        pred_df[f'{name.lower().replace(" ","_").replace("-", "_")}_probability']=prob
        pred_df[f'{name.lower().replace(" ","_").replace("-", "_")}_prediction']=pred
        reports.append(f"=== {name} ===\n{classification_report(y_test,pred,zero_division=0)}\n")
        cm=confusion_matrix(y_test,pred)
        plt.figure(figsize=(4.8,4)); sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',cbar=False,
            xticklabels=['No churn','Churn'],yticklabels=['No churn','Churn'])
        plt.xlabel('Predicted'); plt.ylabel('Actual'); plt.title(f'{name} confusion matrix'); plt.tight_layout()
        safe=name.lower().replace(' ','_').replace('-','_')
        plt.savefig(RESULTS/f'confusion_matrix_{safe}.png',dpi=150); plt.close()
    (RESULTS/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    (RESULTS/'classification_report.txt').write_text('\n'.join(reports),encoding='utf-8')
    pred_df.to_csv(RESULTS/'test_predictions.csv',index=False)
    bundle={'xgb':xgb,'ft':ft,'meta':meta,'feature_columns':list(X.columns),'target':target,
            'threshold':0.5,'data_source':source,'synthetic_data':source.startswith('SYNTHETIC')}
    joblib.dump(bundle,MODELS/'model_bundle.joblib')
    rows=[]
    for name,m in metrics.items(): rows.append(f"| {name} | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} |")
    summary=f"""# Results summary\n\n- **Data source:** {source}\n- **Rows after cleaning:** {len(df)}\n- **Input features:** {X.shape[1]}\n- **Training/test split:** stratified 80/20, random state 42\n- **Stacking:** {folds}-fold OOF predictions; Logistic Regression meta-learner\n- **FT-Transformer epochs:** {epochs}\n\n| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |\n|---|---:|---:|---:|---:|---:|---:|\n{chr(10).join(rows)}\n\n## Interpretation notes\n\n- These are results generated by this implementation, not claimed results from the base paper.\n- If the data source says SYNTHETIC DEMO DATA, do not present these scores as evidence of real-world performance.\n- Compare models on the same held-out test partition. A stack is not automatically better than its base models.\n- Threshold is 0.50 for this initial run; threshold selection should be performed on validation data if business costs justify it.\n"""
    (REPORTS/'RESULTS_SUMMARY.md').write_text(summary,encoding='utf-8')
    print('\nEvaluation results:')
    for name,m in metrics.items(): print(f"{name:18s} accuracy={m['accuracy']:.3f} precision={m['precision']:.3f} recall={m['recall']:.3f} F1={m['f1']:.3f} ROC-AUC={m['roc_auc']:.3f}")
    print(f"Saved metrics, predictions, plots, and model bundle under {ROOT}")
    return metrics
