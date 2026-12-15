"""Input processing has no access to corpus annotations."""
import re
def split(x):
    # Tokenise directly from the sentence, never from UD token boundaries.
    s=x.replace('\u2019',"'").replace('\u2018',"'")
    s=re.sub(r"(?i)(\w)(n't|'s|'ll|'d|'ve|'m|'re)\b",r'\1 \2',s)
    return re.findall(r"(?i)n\'t\b|'(?:s|ll|d|ve|m|re)\b|\w+|[^\w\s]",s)
def norm(s):return re.sub(r'\s+','',s.replace('\u2019',"'").replace('\u2018',"'")).lower()
def units(w):
    return [norm(t) for t in w]
