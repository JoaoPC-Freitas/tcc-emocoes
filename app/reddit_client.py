# app/reddit_client.py
from __future__ import annotations
import os
from typing import List
from pathlib import Path

from dotenv import load_dotenv
import praw
from praw.models import MoreComments

# carrega o .env da raiz do projeto
BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env", override=False)

def get_reddit() -> praw.Reddit:
    client_id = os.getenv("REDDIT_CLIENT_ID")
    client_secret = os.getenv("REDDIT_CLIENT_SECRET", "")
    user_agent = os.getenv("REDDIT_USER_AGENT", "tcc-emocoes/0.1 by u/youruser")
    if not client_id or not user_agent:
        raise RuntimeError("Configure REDDIT_CLIENT_ID e REDDIT_USER_AGENT no .env")

    return praw.Reddit(
        client_id=client_id,
        client_secret=client_secret or None,  # installed app pode ser vazio
        user_agent=user_agent,
        check_for_async=False,
    )

def fetch_subreddit_texts(
    subreddit: str,
    limit_posts: int = 20,
    include_comments: bool = False,
    comments_per_post: int = 0,
    sort: str = "hot",
    time_filter: str = "day",
    skip_stickies: bool = True,
    skip_automod: bool = True,
) -> List[str]:
    r = get_reddit()
    sr = r.subreddit(subreddit)

    sort = (sort or "hot").lower()
    if sort == "new":
        it = sr.new(limit=limit_posts)
    elif sort == "top":
        it = sr.top(time_filter=time_filter, limit=limit_posts)
    elif sort == "rising":
        it = sr.rising(limit=limit_posts)
    elif sort == "controversial":
        it = sr.controversial(time_filter=time_filter, limit=limit_posts)
    else:
        it = sr.hot(limit=limit_posts)

    texts: List[str] = []
    for s in it:
        # filtros de memorandos/anúncios
        if skip_stickies and getattr(s, "stickied", False):
            continue
        if skip_automod and str(getattr(s, "author", "")).lower() == "automoderator":
            continue

        chunks = []
        if getattr(s, "title", None):
            chunks.append(str(s.title))
        if getattr(s, "selftext", None):
            chunks.append(str(s.selftext))
        main_txt = " ".join(chunks).strip()
        if main_txt:
            texts.append(main_txt)

        if include_comments and comments_per_post > 0:
            try:
                s.comments.replace_more(limit=0)
                for c in s.comments[:comments_per_post]:
                    body = getattr(c, "body", None)
                    if body:
                        t = str(body).strip()
                        if t:
                            texts.append(t)
            except Exception:
                pass

    return texts
