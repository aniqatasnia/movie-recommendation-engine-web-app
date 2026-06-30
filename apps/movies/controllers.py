"""
This file defines actions, i.e. functions the URLs are mapped into
The @action(path) decorator exposed the function at URL:

    http://127.0.0.1:8000/{app_name}/{path}

If app_name == '_default' then simply

    http://127.0.0.1:8000/{path}

If path == 'index' it can be omitted:

    http://127.0.0.1:8000/

The path follows the bottlepy syntax.

@action.uses('generic.html')  indicates that the action uses the generic.html template
@action.uses(session)         indicates that the action uses the session
@action.uses(db)              indicates that the action uses the db
@action.uses(T)               indicates that the action uses the i18n & pluralization
@action.uses(auth.user)       indicates that the action requires a logged in user
@action.uses(auth)            indicates that the action requires the auth object

session, db, T, auth, and tempates are examples of Fixtures.
Warning: Fixtures MUST be declared with @action.uses({fixtures}) else your app will result in undefined behavior
"""
from yatl.helpers import A
from py4web import URL, abort, action, redirect, request
from .common import (T, auth, authenticated, cache, db, flash, logger, session,
                     unauthenticated)
import os
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

@action("index")
@action.uses("index.html", auth, T)
def index():
    user = auth.get_user()
    message = T("Hello {first_name}").format(**user) if user else T("Hello")
    return dict(message=message)

# load the model once when the server/app starts
def load_recommendations(): 
    CSV_PATH = os.path.join(os.path.dirname(__file__), 'static', 'movie_dataset.csv')
    movie_dataset_df = pd.read_csv(CSV_PATH)
    print("movie_dataset_df loaded in memory")
    return movie_dataset_df
movie_dataset_df = load_recommendations()
print(movie_dataset_df.head())

# helper methods
def get_title_from_index(index):
	return movie_dataset_df[movie_dataset_df.index == index]["title"].values[0]

def get_index_from_title(title):
	return movie_dataset_df[movie_dataset_df.title == title]["index"].values[0]

# Select features and create a column in DF which combines all selected features
features = ['keywords', 'cast', 'genres', 'director']
for feature in features:
	movie_dataset_df[feature] = movie_dataset_df[feature].fillna('')
def combine_features(row):
	try:
		return row['keywords'] + " " + row['cast'] + " " + row['genres'] + " " + row['director']
	except:
		print("Error:", row)
movie_dataset_df["combined_features"] = movie_dataset_df.apply(combine_features, axis=1)

# helper method to avoid recommending a movie if the user has already seen it
def check_seen(recommended_movie,watched_movies):
    for movie_id,movie in watched_movies.items():
        if recommended_movie == movie["title"]:
            return True
    return False

def get_similar_movies(movie_name):
    # compute cosine similarity
    cv = CountVectorizer()
    count_matrix = cv.fit_transform(movie_dataset_df["combined_features"])
    cosine_sim = cosine_similarity(count_matrix)
    movie_user_likes = movie_name
    try:
        # list of similar movies in descending order of similarity score
        movie_index = get_index_from_title(movie_user_likes)
        similar_movies = list(enumerate(cosine_sim[movie_index]))
        sorted_similar_movies = sorted(similar_movies, key=lambda x: x[1], reverse=True)
    except Exception as e:
        print(f"get_similar_movies --> ERROR FOR '{movie_name}':", e)
        sorted_similar_movies = pd.Series([])   
    return sorted_similar_movies

@action("get_recommendations", method=["POST"])
def get_recommendations():
    data = request.json or {}
    watched_movies = data.get("watched_movies", {})
    print(watched_movies)

    similar_movies_list = []

    for movie_id, movie in watched_movies.items():
        # Extract the title string from frontend request
        title = None
        if isinstance(movie, dict):
            title = movie.get("title")
        elif isinstance(movie, str):
            title = movie

        # Skip movie if matching title not available
        if not title:
            continue

        try:
            similar_data = get_similar_movies(title)
            movie_entry = pd.DataFrame(similar_data, columns=["movie_index", "score"])
            # Map indices back to titles
            movie_entry["title"] = movie_entry["movie_index"].apply(
                get_title_from_index
            )
            movie_entry = movie_entry.groupby("title")["score"].max()
            similar_movies_list.append(movie_entry)
        except Exception as e:
            print(f"Error processing movie '{title}': {e}")
            continue

    # Return an empty list safely if no movies were successfully processed
    if not similar_movies_list:
        return {"recommended_movies": []}

    similar_movies = pd.concat(similar_movies_list, axis=1).fillna(0)
    all_recommend = similar_movies.sum(axis=1).sort_values(ascending=False)

    recommended_movies = []
    for movie, score in all_recommend.items():
        if not check_seen(movie, watched_movies):
            recommended_movies.append(movie)

    if len(recommended_movies) > 100:
        recommended_movies = recommended_movies[0:100]

    return {"recommended_movies": recommended_movies}