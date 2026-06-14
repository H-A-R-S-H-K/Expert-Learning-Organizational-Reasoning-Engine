import json
import chromadb
from sentence_transformers import SentenceTransformer
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"
CHROMA_DIR = Path(__file__).parent.parent / "chroma_db"
COLLECTION_NAME = "knowledge_base"


def _load_slack_threads():
    with open(DATA_DIR / "slack_threads.json") as f:
        threads = json.load(f)
    chunks = []
    for thread in threads:
        messages = "\n".join(
            f"{m['user']} [{m['timestamp']}]: {m['text']}"
            for m in thread["messages"]
        )
        text = (
            f"Slack #{thread['channel']} | {thread['date']} | Topic: {thread['topic']}\n\n"
            f"{messages}"
        )
        chunks.append({
            "id": thread["id"],
            "text": text,
            "source_type": "slack",
            "source_id": thread["id"],
            "title": thread["topic"],
        })
    return chunks


def _load_issues():
    with open(DATA_DIR / "issues.json") as f:
        issues = json.load(f)
    chunks = []
    for issue in issues:
        comments = "\n".join(
            f"{c['user']} [{c['date']}]: {c['text']}"
            for c in issue.get("comments", [])
        )
        text = (
            f"Issue {issue['id']}: {issue['title']}\n"
            f"Status: {issue['status']} | Priority: {issue['priority']} | Assignee: {issue['assignee']}\n\n"
            f"{issue['description']}"
        )
        if comments:
            text += f"\n\nComments:\n{comments}"
        chunks.append({
            "id": issue["id"],
            "text": text,
            "source_type": "issue",
            "source_id": issue["id"],
            "title": issue["title"],
        })
    return chunks


def _load_wiki():
    with open(DATA_DIR / "wiki_docs.json") as f:
        docs = json.load(f)
    chunks = []
    for doc in docs:
        text = (
            f"Wiki: {doc['title']}\n"
            f"Owner: {doc['owner']} | Last updated: {doc['last_updated']}\n\n"
            f"{doc['content']}"
        )
        chunks.append({
            "id": doc["id"],
            "text": text,
            "source_type": "wiki",
            "source_id": doc["id"],
            "title": doc["title"],
        })
    return chunks


def _load_repo():
    with open(DATA_DIR / "repo_data.json") as f:
        prs = json.load(f)
    chunks = []
    for pr in prs:
        commits = "\n".join(
            f"  {c['hash']}: {c['message']} ({c['date']})"
            for c in pr.get("commits", [])
        )
        comments = "\n".join(
            f"{c['user']}: {c['text']}"
            for c in pr.get("comments", [])
        )
        text = (
            f"PR {pr['id']}: {pr['title']}\n"
            f"Author: {pr['author']} | Service: {pr['service']} | Status: {pr['status']}"
        )
        if pr.get("merged_at"):
            text += f" | Merged: {pr['merged_at']}"
        text += f"\nDBA Review: {pr.get('dba_review', 'N/A')}\n\n{pr['description']}"
        if commits:
            text += f"\n\nCommits:\n{commits}"
        if comments:
            text += f"\n\nReview comments:\n{comments}"
        chunks.append({
            "id": pr["id"],
            "text": text,
            "source_type": "repo",
            "source_id": pr["id"],
            "title": pr["title"],
        })
    return chunks


def load_all_chunks() -> list[dict]:
    """Single source of truth for all knowledge-base chunks (used by vector + BM25 indexes)."""
    chunks = []
    chunks.extend(_load_slack_threads())
    chunks.extend(_load_issues())
    chunks.extend(_load_wiki())
    chunks.extend(_load_repo())
    return chunks


def build_index(force: bool = False):
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        if not force:
            print("Index already exists. Pass force=True to rebuild.")
            return client.get_collection(COLLECTION_NAME)
        client.delete_collection(COLLECTION_NAME)

    print("Loading knowledge sources...")
    chunks = load_all_chunks()
    print(f"  {len(chunks)} chunks loaded")

    print("Embedding chunks (downloading model on first run ~90MB)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode([c["text"] for c in chunks], show_progress_bar=True)

    print("Storing in ChromaDB...")
    collection = client.create_collection(
        COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=[c["id"] for c in chunks],
        embeddings=embeddings.tolist(),
        documents=[c["text"] for c in chunks],
        metadatas=[
            {
                "source_type": c["source_type"],
                "source_id": c["source_id"],
                "title": c["title"],
            }
            for c in chunks
        ],
    )
    print(f"Index built: {len(chunks)} chunks stored.")
    return collection


if __name__ == "__main__":
    build_index(force=True)
