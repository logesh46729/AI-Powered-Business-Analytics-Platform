"""Streamlit dashboard for saved churn model results and predictions."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'results'; MODELS=ROOT/'models'
st.set_page_config(page_title='AI-Powered Business Analytics',page_icon='📊',layout='wide')
st.title('AI-Powered Business Analytics Platform')
st.caption('Customer churn prediction • Model evaluation • Business insights')

metrics_path=RESULTS/'metrics.json'; pred_path=RESULTS/'test_predictions.csv'; bundle_path=MODELS/'model_bundle.joblib'
if not metrics_path.exists() or not bundle_path.exists():
    st.warning('No trained model/results found. Run `python run_pipeline.py` first, then refresh this page.')
    st.stop()
metrics=json.loads(metrics_path.read_text(encoding='utf-8'))
bundle=joblib.load(bundle_path)
if bundle.get('synthetic_data'):
    st.warning('Synthetic demo data was used because the public CSV was unavailable. Do not report these metrics as real-data results.')
st.subheader('Model performance')
cols=st.columns(len(metrics))
for col,(name,m) in zip(cols,metrics.items()):
    col.metric(name, f"F1 {m['f1']:.3f}", f"ROC-AUC {m['roc_auc']:.3f}")

if pred_path.exists():
    pred=pd.read_csv(pred_path)
    a,b,c=st.columns(3)
    a.metric('Test customers',f'{len(pred):,}')
    b.metric('Actual churn rate',f"{pred['actual_churn'].mean():.1%}")
    prob_col='stacking_ensemble_probability'
    if prob_col in pred:
        c.metric('Stacked high-risk share',f"{(pred[prob_col]>=bundle.get('threshold',.5)).mean():.1%}")
    st.subheader('Model comparison')
    comp=pd.DataFrame(metrics).T[['accuracy','precision','recall','f1','roc_auc','pr_auc']]
    st.dataframe(comp.style.format('{:.3f}'),use_container_width=True)
    st.bar_chart(comp[['precision','recall','f1','roc_auc','pr_auc']])
    st.subheader('Churn-risk probability distribution')
    if prob_col in pred:
        st.bar_chart(pd.cut(pred[prob_col],bins=[0,.2,.4,.6,.8,1.000001],include_lowest=True).value_counts().sort_index())
    st.download_button('Download test predictions CSV',pred.to_csv(index=False).encode('utf-8'),
                       file_name='test_predictions.csv',mime='text/csv')

st.subheader('EDA figures')
for filename,caption in [('churn_distribution.png','Observed churn distribution'),('churn_by_contract.png','Observed churn rate by contract'),
                         ('confusion_matrix_ft_transformer.png','FT-Transformer confusion matrix'),
                         ('confusion_matrix_xgboost.png','XGBoost confusion matrix'),
                         ('confusion_matrix_stacking_ensemble.png','Stacking ensemble confusion matrix')]:
    path=RESULTS/filename
    if path.exists():
        st.image(str(path),caption=caption,width=500)

st.subheader('Predict customers from a CSV')
st.write('Upload a CSV with the same feature columns used during training. The target column is optional; customer IDs are ignored by the models.')
upload=st.file_uploader('Upload customer CSV',type=['csv'])
if upload is not None:
    try:
        incoming=pd.read_csv(upload)
        target=bundle['target']
        incoming=incoming.drop(columns=[target],errors='ignore')
        missing=[c for c in bundle['feature_columns'] if c not in incoming.columns]
        if missing: st.error(f'Missing required feature columns: {missing}')
        else:
            X=incoming[bundle['feature_columns']].copy()
            p_ft=bundle['ft'].predict_proba(X)[:,1]
            p_xgb=bundle['xgb'].predict_proba(X)[:,1]
            p_stack=bundle['meta'].predict_proba(np.column_stack([p_ft,p_xgb]))[:,1]
            output=incoming.copy()
            output['ft_transformer_churn_probability']=p_ft
            output['xgboost_churn_probability']=p_xgb
            output['stacked_churn_probability']=p_stack
            output['risk_category']=pd.cut(p_stack,bins=[-0.000001,.3,.6,1.000001],labels=['Lower','Medium','Higher'])
            st.dataframe(output.head(100),use_container_width=True)
            st.download_button('Download predictions',output.to_csv(index=False).encode('utf-8'),
                               file_name='customer_churn_predictions.csv',mime='text/csv')
    except Exception as exc:
        st.error(f'Could not score this CSV: {exc}')

st.caption('Predictions are estimates, not guarantees. Use only with appropriate data permissions and validate before operational use.')
