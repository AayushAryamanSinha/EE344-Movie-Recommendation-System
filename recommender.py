"""Movie rating prediction and genre-based recommendations."""
from pathlib import Path
import urllib.request, zipfile, io
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


def load_data(demo=False):
    if demo:
        # Artificial ratings for smoke testing only; not MovieLens results.
        rng = np.random.default_rng(42)
        movies = pd.DataFrame({'movieId': range(1,81), 'title': [f'Synthetic movie {i}' for i in range(1,81)], 'genres': rng.choice(['Action','Comedy','Drama','Sci-Fi'],80)})
        rows=[]
        for u in range(1,101):
            for m in rng.choice(movies.movieId,25,replace=False):
                rows.append((u,m,float(np.clip(np.round((3+0.9*np.cos(u%4-m%4)+rng.normal(0,.65))*2)/2,.5,5))))
        return pd.DataFrame(rows,columns=['userId','movieId','rating']),movies
    root=Path('data/ml-latest-small')
    if not (root/'ratings.csv').exists():
        root.parent.mkdir(exist_ok=True)
        url='https://files.grouplens.org/datasets/movielens/ml-latest-small.zip'
        with urllib.request.urlopen(url,timeout=60) as response:
            with zipfile.ZipFile(io.BytesIO(response.read())) as archive:
                for name in ['ratings.csv','movies.csv']:
                    root.mkdir(exist_ok=True)
                    (root/name).write_bytes(archive.read('ml-latest-small/'+name))
    return pd.read_csv(root/'ratings.csv'),pd.read_csv(root/'movies.csv')


def split_ratings(ratings, seed=42):
    rng=np.random.default_rng(seed); test=[]
    for _, group in ratings.groupby('userId'):
        if len(group)>1: test.extend(rng.choice(group.index,max(1,int(.2*len(group))),replace=False))
    return ratings.drop(test), ratings.loc[test]


class Recommender:
    def fit(self, train, factors=16, epochs=25, neighbors=20, seed=42):
        self.users={v:i for i,v in enumerate(train.userId.unique())}; self.items={v:i for i,v in enumerate(train.movieId.unique())}
        self.mean=train.rating.mean(); self.movie_means=train.groupby('movieId').rating.mean(); self.neighbors=neighbors
        u=train.userId.map(self.users).to_numpy(); m=train.movieId.map(self.items).to_numpy(); r=train.rating.to_numpy()
        shape=(len(self.users),len(self.items)); self.matrix=csr_matrix((r,(u,m)),shape=shape)
        self.user_mean=np.asarray(self.matrix.sum(1)).ravel()/np.diff(self.matrix.indptr)
        centered=csr_matrix((r-self.user_mean[u],(u,m)),shape=shape)
        self.sim=cosine_similarity(centered); np.fill_diagonal(self.sim,0)
        rng=np.random.default_rng(seed); self.P=rng.normal(0,.1,(shape[0],factors)); self.Q=rng.normal(0,.1,(shape[1],factors)); self.bu=np.zeros(shape[0]); self.bi=np.zeros(shape[1]); self.loss=[]
        # Mini-batch SGD on observed entries only; L2 regularization.
        for epoch in range(epochs):
            for batch in np.array_split(rng.permutation(len(r)),max(1,int(np.ceil(len(r)/256)))):
                a,b=u[batch],m[batch]; p=self.P[a].copy(); q=self.Q[b].copy(); e=r[batch]-self.mean-self.bu[a]-self.bi[b]-np.sum(p*q,axis=1)
                lr=.008; reg=.03
                np.add.at(self.P,a,lr*(e[:,None]*q-reg*p)); np.add.at(self.Q,b,lr*(e[:,None]*p-reg*q)); np.add.at(self.bu,a,lr*(e-reg*self.bu[a])); np.add.at(self.bi,b,lr*(e-reg*self.bi[b]))
            self.loss.append(float(np.sqrt(np.mean((r-self.mean-self.bu[u]-self.bi[m]-np.sum(self.P[u]*self.Q[m],axis=1))**2))))
        return self

    def predict(self, user, movie, method='factorization'):
        base=self.movie_means.get(movie,self.mean); u=self.users.get(user); m=self.items.get(movie)
        if method=='baseline' or u is None or m is None: return float(base)
        if method=='factorization': score=self.mean+self.bu[u]+self.bi[m]+self.P[u]@self.Q[m]
        elif method=='collaborative':
            col=self.matrix[:,m].tocoo(); ids=col.row; vals=col.data; sims=self.sim[u,ids]; keep=np.flatnonzero(sims>0); keep=keep[np.argsort(sims[keep])[-self.neighbors:]]
            score=self.user_mean[u]+np.dot(sims[keep],vals[keep]-self.user_mean[ids[keep]])/sims[keep].sum() if len(keep) else base
        else: raise ValueError(method)
        return float(np.clip(score,.5,5))

    def recommend(self,movies,user=None,genres=(),n=10):
        candidates=movies.copy()
        if user in self.users:
            seen=set(self.matrix[self.users[user]].indices); candidates=candidates[~candidates.movieId.map(lambda m:self.items.get(m) in seen)]
        candidates=candidates[candidates.movieId.isin(self.items)].copy()
        candidates['predicted_rating']=[self.predict(user,m) for m in candidates.movieId]
        preferences=set(genres); candidates['genre_match']=candidates.genres.map(lambda g:len(preferences.intersection(g.split('|')))/max(1,len(preferences)))
        candidates['score']=candidates.predicted_rating+.5*candidates.genre_match
        return candidates.sort_values('score',ascending=False).head(n)[['title','genres','predicted_rating','score']]
