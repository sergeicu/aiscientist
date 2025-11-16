#!/bin/bash
# Helper script to merge remaining tasks

# Wave 1 remaining tasks
echo "Merging remaining Wave 1 tasks..."

# Task 6
echo "Merging Task 6: UMAP Visualization..."
git merge origin/claude/task-06-umap-viz-01DYwD5E7z5DmHuMew7Ef6D1 --no-ff -m "Merge Task 6: UMAP Clustering Visualization" || echo "Conflicts detected"

# Task 7
echo "Merging Task 7: Network & Geo Visualization..."
git merge origin/claude/task-07-network-geo-viz-01K8MCBorPeAuwy2WMxAQzHm --no-ff -m "Merge Task 7: Network & Geographic Visualization" || echo "Conflicts detected"

# Task 8
echo "Merging Task 8: Embeddings & Vector Store..."
git merge origin/claude/task-08-embeddings-vectorstore-01SYDsesACEAQSUyBbNcFUVX --no-ff -m "Merge Task 8: Embeddings & Vector Store" || echo "Conflicts detected"
