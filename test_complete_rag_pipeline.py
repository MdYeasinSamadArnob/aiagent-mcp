#!/usr/bin/env python3
"""Comprehensive test for the complete RAG pipeline"""

import asyncio
import json
from banking_rag_system import BankingRAGSystem

async def test_complete_rag_pipeline():
    """Test the complete RAG pipeline with real queries"""
    
    print("🚀 Testing Complete Banking RAG Pipeline")
    print("=" * 60)
    
    # Initialize system
    rag_system = BankingRAGSystem()
    
    # Test queries with expected behaviors
    test_cases = [
        {
            "query": "Show me customers with account balance over $50000",
            "expected_type": "customer_search",
            "description": "High balance customer lookup"
        },
        {
            "query": "Find all transactions from Amazon in the last month",
            "expected_type": "transaction_search", 
            "description": "Merchant-specific transaction search"
        },
        {
            "query": "What are the top 5 spending customers this year?",
            "expected_type": "analytics",
            "description": "Customer analytics query"
        },
        {
            "query": "Show me suspicious transactions over $10000",
            "expected_type": "transaction_search",
            "description": "Fraud detection query"
        },
        {
            "query": "List customers who haven't made transactions in 6 months",
            "expected_type": "analytics",
            "description": "Inactive customer analysis"
        }
    ]
    
    results = []
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n📝 Test {i}: {test_case['description']}")
        print(f"Query: {test_case['query']}")
        print("-" * 50)
        
        try:
            # Test query generation
            print("🔍 Generating queries...")
            queries = await rag_system.query_generator.generate_queries(test_case['query'])
            
            if queries:
                if isinstance(queries, dict) and 'queries' in queries:
                    query_list = queries['queries']
                    print(f"✅ Generated {len(query_list)} queries")
                    for j, query in enumerate(query_list[:2]):  # Show first 2
                        print(f"   Query {j+1}: {query.get('type', 'unknown')} - {query.get('description', 'No description')}")
                elif isinstance(queries, list):
                    print(f"✅ Generated {len(queries)} queries")
                    for j, query in enumerate(queries[:2]):  # Show first 2
                        print(f"   Query {j+1}: {query.get('type', 'unknown')} - {query.get('description', 'No description')}")
                else:
                    print(f"   Queries type: {type(queries)}")
            else:
                print("❌ No queries generated")
                
            # Test search execution
            print("🔎 Executing searches...")
            if queries and isinstance(queries, dict) and 'queries' in queries:
                search_results = await rag_system.search_engine.execute_searches(queries['queries'][:3])  # Limit to 3
            elif queries and isinstance(queries, list):
                search_results = await rag_system.search_engine.execute_searches(queries[:3])  # Limit to 3
            else:
                search_results = []
            
            if search_results:
                print(f"✅ Found {len(search_results)} search results")
                total_hits = 0
                for result in search_results:
                    if isinstance(result, dict) and 'hits' in result:
                        hits_value = result.get('hits', [])
                        if isinstance(hits_value, list):
                            total_hits += len(hits_value)
                        elif isinstance(hits_value, int):
                            total_hits += hits_value
                    elif isinstance(result, dict) and 'total' in result:
                        total_hits += result.get('total', 0)
                print(f"   Total hits: {total_hits}")
            else:
                print("❌ No search results")
                total_hits = 0
                
            # Test response generation
            print("💬 Generating response...")
            if search_results:
                # Use the response generator directly
                response_data = await rag_system.response_generator.generate_response(
                    test_case['query'], 
                    search_results[:5] if isinstance(search_results, list) else []
                )
                response = response_data.get("response", "")
            else:
                response = ""
            
            if response and len(response.strip()) > 10:
                print(f"✅ Generated response ({len(response)} chars)")
                print(f"   Preview: {response[:100]}...")
            else:
                print("❌ No response generated")
                
            # Record results
            query_count = 0
            if isinstance(queries, dict) and 'queries' in queries:
                query_count = len(queries['queries'])
            elif isinstance(queries, list):
                query_count = len(queries)
                
            results.append({
                "test": test_case['description'],
                "query_success": bool(queries),
                "search_success": bool(search_results),
                "response_success": bool(response and len(response.strip()) > 10),
                "query_count": query_count,
                "hit_count": total_hits if search_results else 0,
                "response_length": len(response) if response else 0
            })
            
        except Exception as e:
            print(f"❌ Error: {e}")
            results.append({
                "test": test_case['description'],
                "query_success": False,
                "search_success": False,
                "response_success": False,
                "error": str(e)
            })
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 PIPELINE TEST SUMMARY")
    print("=" * 60)
    
    total_tests = len(results)
    query_successes = sum(1 for r in results if r.get('query_success', False))
    search_successes = sum(1 for r in results if r.get('search_success', False))
    response_successes = sum(1 for r in results if r.get('response_success', False))
    
    print(f"Query Generation: {query_successes}/{total_tests} ({query_successes/total_tests*100:.1f}%)")
    print(f"Search Execution: {search_successes}/{total_tests} ({search_successes/total_tests*100:.1f}%)")
    print(f"Response Generation: {response_successes}/{total_tests} ({response_successes/total_tests*100:.1f}%)")
    
    complete_pipeline = sum(1 for r in results if all([
        r.get('query_success', False),
        r.get('search_success', False), 
        r.get('response_success', False)
    ]))
    
    print(f"Complete Pipeline: {complete_pipeline}/{total_tests} ({complete_pipeline/total_tests*100:.1f}%)")
    
    # Detailed results
    print(f"\n📋 Detailed Results:")
    for result in results:
        status = "✅" if all([
            result.get('query_success', False),
            result.get('search_success', False),
            result.get('response_success', False)
        ]) else "❌"
        
        print(f"{status} {result['test']}")
        if 'error' in result:
            print(f"   Error: {result['error']}")
        else:
            print(f"   Queries: {result.get('query_count', 0)}, Hits: {result.get('hit_count', 0)}, Response: {result.get('response_length', 0)} chars")
    
    # Success criteria
    success_rate = complete_pipeline / total_tests
    if success_rate >= 0.8:
        print(f"\n🎉 SUCCESS: Pipeline success rate {success_rate*100:.1f}% meets target (≥80%)")
        return True
    else:
        print(f"\n⚠️  WARNING: Pipeline success rate {success_rate*100:.1f}% below target (≥80%)")
        return False

if __name__ == "__main__":
    success = asyncio.run(test_complete_rag_pipeline())
    exit(0 if success else 1)