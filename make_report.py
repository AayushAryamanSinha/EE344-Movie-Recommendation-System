from pathlib import Path
import json
import pandas as pd
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from xml.sax.saxutils import escape

def make_report(repo_url):
    r=Path('results'); s=json.loads((r/'summary.json').read_text()); m=pd.read_csv(r/'model_comparison.csv'); t=pd.read_csv(r/'tuning.csv'); warm=pd.read_csv(r/'warm_recommendations.csv'); cold=pd.read_csv(r/'cold_recommendations.csv')
    demo=s['demo']; mode='Synthetic smoke test (NOT MovieLens)' if demo else 'MovieLens Latest Small'; winner=m.loc[m.RMSE.idxmin()]; base=m.iloc[0]; delta=(base.RMSE-winner.RMSE)/base.RMSE*100
    body=ParagraphStyle('body',fontName='Times-Roman',fontSize=11,leading=14,spaceAfter=8)
    heading=ParagraphStyle('heading',parent=body,fontName='Times-Bold',spaceBefore=10,spaceAfter=6)
    title=ParagraphStyle('title',parent=heading,alignment=1,leading=15)
    story=[]
    def p(txt,style=body): story.append(Paragraph(txt,style))
    def h(txt): p(txt,heading)
    def fig(name,caption,w=330):
        from PIL import Image as PILImage
        path=r/name; a,b=PILImage.open(path).size; story.append(Image(str(path),width=w,height=w*b/a)); p(caption)
    def table(rows,widths):
        tab=Table(rows,colWidths=widths,hAlign='LEFT'); tab.setStyle(TableStyle([('FONTNAME',(0,0),(-1,-1),'Times-Roman'),('FONTNAME',(0,0),(-1,0),'Times-Bold'),('FONTSIZE',(0,0),(-1,-1),11),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e6e6e6')),('LINEBELOW',(0,0),(-1,0),.6,colors.black),('LINEBELOW',(0,-1),(-1,-1),.6,colors.black),('BOTTOMPADDING',(0,0),(-1,-1),6)])); story.append(tab); story.append(Spacer(1,8))
    p('Movie Recommendation System Using Collaborative Filtering',title)
    p('EE 344 | Aayush Sinha and Yash Pant | December 11, 2026',title)
    p('GitHub: '+escape(repo_url))
    if demo: p('<b>INCOMPLETE FINAL DRAFT:</b> The repository URL is proposed, not verified. All numerical results below are synthetic; replace by running the real-data pipeline before submission.')
    h('Abstract'); p(f'This project compares three approaches to predicting movie ratings: a movie-average baseline, user-based collaborative filtering and regularized matrix factorization. We also investigate genre-based personalization for users with limited rating histories. Experiments in this version use {mode}. The models are evaluated using held-out root mean squared error (RMSE) and mean absolute error (MAE), with validation-based selection of latent dimensionality.')
    h('1. Introduction'); p('Movie recommendation systems help users discover content without manually searching through thousands of titles. Popularity alone cannot capture individual taste; two users may give very different ratings to the same movie. Our goal is to study whether similarities in historical ratings and low-dimensional latent representations improve predictions over a simple movie-average model.')
    p('The project relates to linear algebra through rating matrices, regression through prediction error, and optimization through regularized factor learning. The proposal emphasized collaborative filtering and matrix factorization; the midterm report added personal preferences. We implement the latter through explicit genre inputs rather than attempting to infer personality from ratings alone.')
    p('Our research question is whether personalized models improve rating prediction on a held-out sample and how latent dimensionality affects validation error. A secondary goal is to demonstrate a practical ranking interface for users with and without rating histories.')
    h('Related work'); p('GroupLens provides MovieLens ratings and movie metadata for recommender-system research [1]. Koren et al. describe latent-factor approaches that model user and item interactions with low-dimensional vectors and rating biases [2]. We use these ideas in a small, reproducible Python implementation.')
    story.append(PageBreak()); h('2. Dataset and preprocessing'); p(f'The experimental dataset in this version is {mode}. It contains {s["ratings"]:,} ratings from {s["users"]:,} users and {s["movies"]:,} catalog movies. Ratings are represented by user ID, movie ID and a numerical score; movie records include titles and genres. MovieLens additionally provides timestamps, which are not used in this model.')
    table([['Statistic','Value'],['Ratings',f'{s["ratings"]:,}'],['Users',f'{s["users"]:,}'],['Catalog movies',f'{s["movies"]:,}'],['Observed density',f'{s["density"]:.2%}'],['Training / validation / test',f'{s["train"]:,} / {s["validation"]:,} / {s["test"]:,}']],[235,233])
    fig('rating_distribution.png','Figure 1. Distribution of ratings in the experimental dataset.',310)
    p('The user-item matrix is stored in sparse form. Missing entries are not treated as zero ratings in the factorization objective. We hold out approximately 20% of ratings per user for testing, then split approximately 20% of the remaining ratings for validation. Random seeds 42 and 43 make the procedure reproducible. Model fitting and parameter selection never use test ratings. The final model is retrained on training and validation data.')
    story.append(PageBreak()); h('3. Recommendation algorithms')
    h('3.1 Movie-average baseline'); p('The baseline predicts the mean training rating for each movie. If the movie is absent from training, it predicts the overall training mean. This provides a non-personalized reference for comparison.')
    h('3.2 User-based collaborative filtering'); p('We subtract each user’s mean from their observed ratings and compute cosine similarity between the resulting sparse vectors. For a target user and movie, the model selects up to 20 positively similar neighbors who rated the movie. It predicts the target user’s mean plus a similarity-weighted average of the neighbors’ mean-centered ratings. If no suitable neighbors exist, it falls back to the baseline. This method is sensitive to the number of shared ratings.')
    h('3.3 Regularized matrix factorization'); p('We approximate an observed rating using a global mean, user bias, movie bias and the dot product of two latent vectors. In notation, the prediction is r_hat(u,i) = mu + b_u + b_i + p_u · q_i. The model minimizes squared prediction error on observed training entries with L2 regularization on the parameters. Mini-batch stochastic gradient updates use learning rate 0.008, regularization 0.03 and 25 epochs. We compare latent dimensions of 4, 8, 16 and 32, choosing the lowest validation RMSE.')
    h('3.4 Preference-based ranking'); p('For an existing user, we exclude movies already rated in training and rank remaining candidates using the factorization prediction plus a genre bonus. The bonus is 0.5 multiplied by the fraction of requested genres present in the movie. New users receive the movie-average prediction plus the same genre bonus. The bonus changes the ranking score, not the rating prediction used for evaluation.')
    h('3.5 Evaluation'); p('RMSE is the square root of the mean squared difference between predicted and true ratings. MAE is the mean absolute difference. Both are measured in rating units; lower values are better. Predictions are clipped to the valid rating range of 0.5 to 5.0. These measures evaluate rating prediction, not the quality of a top-N ranking.')
    story.append(PageBreak()); h('4. Experimental results'); p(f'Validation selected {s["best"]} latent factors. The final factorization training RMSE was {s["final_training_rmse"]:.4f}. The table summarizes held-out test errors on {mode}.')
    table([['Model','RMSE','MAE']]+[[str(x.Model).capitalize(),f'{x.RMSE:.4f}',f'{x.MAE:.4f}'] for x in m.itertuples()],[230,119,119])
    fig('comparison.png','Figure 2. Held-out test errors by model.',255)
    fig('tuning.png','Figure 3. Validation RMSE versus latent dimensionality.',255)
    p(f'The lowest test RMSE was obtained by {winner.Model} ({winner.RMSE:.4f}), a {delta:.1f}% reduction relative to the baseline. This result applies only to the dataset and split used here. '+('The synthetic results establish that the implementation runs but cannot establish real-world effectiveness.' if demo else 'The comparison illustrates performance on this held-out MovieLens split; different splits or parameter choices may change the ranking.'))
    story.append(PageBreak()); h('5. Demonstration, limitations and conclusion')
    p('For a cold-start user requesting comedy, the recommender returns movies ordered by the movie-average prediction and genre bonus. Example output from this run is shown below.')
    rows=[['Title','Score']]+[[Paragraph(escape(str(x.title)),body),f'{x.score:.2f}'] for x in cold.head(3).itertuples()]; table(rows,[385,83])
    h('Limitations'); p('Sparse rating histories can make user similarities unreliable. Matrix factorization cannot learn a personalized latent vector for a user absent from training. Genre preferences offer a simple fallback but do not capture detailed interests or personality. Movie-average scores can also be noisy for rarely rated movies. We do not evaluate ranking metrics or collect explicit satisfaction feedback. Random per-user splitting does not reproduce a chronological deployment scenario, and a single split does not quantify variation across seeds.')
    h('Conclusion'); p(f'The project implements three rating-prediction methods and a preference-aware ranking interface. On {mode}, {winner.Model} achieved the lowest test RMSE. '+('Real MovieLens results remain unmeasured in this draft because the dataset download was unavailable; the synthetic results should not be interpreted as real-user evidence.' if demo else 'These results compare the methods on actual user ratings, while the preference demonstration illustrates how the system can serve users without a rating history.'))
    p('Future work could use chronological evaluation, ranking metrics such as precision@K or NDCG, similarity shrinkage and more systematic tuning. The repository includes the Python code, reproducible notebook, experiment outputs and report generator.')
    h('References'); p('[1] GroupLens Research. MovieLens Datasets. https://grouplens.org/datasets/movielens/'); p('[3] F. M. Harper and J. A. Konstan. The MovieLens Datasets: History and Context. ACM TiiS, 5(4), 2015. doi:10.1145/2827872.'); p('[2] Y. Koren, R. Bell, and C. Volinsky. Matrix Factorization Techniques for Recommender Systems. IEEE Computer, 42(8), 30–37, 2009.')
    def page(canvas,doc): canvas.setFont('Times-Roman',11); canvas.drawCentredString(306,36,str(doc.page))
    SimpleDocTemplate('report.pdf',pagesize=letter,rightMargin=72,leftMargin=72,topMargin=72,bottomMargin=72).build(story,onFirstPage=page,onLaterPages=page)
