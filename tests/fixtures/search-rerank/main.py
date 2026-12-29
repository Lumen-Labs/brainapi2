def register(context):
    import search_rerank_impl as rerank
    from search_rerank_routes import router

    context.register_search_reranker("cross-encoder", rerank.rerank)
    context.include_router(router, prefix="/search-rerank")
