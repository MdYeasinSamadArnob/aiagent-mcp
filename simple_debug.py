#!/usr/bin/env python3
"""Simple debug for banking RAG system"""

import asyncio
from banking_rag_system import BankingRAGSystem

async def simple_test():
    """Simple test of the banking RAG system"""
    
    print("🏦 Testing Banking RAG System")
    print("=" * 40)
    
    try:
        # Initialize system
        rag_system = BankingRAGSystem()
        print("✅ System initialized")
        
        # Test query
        query = "Show me customers with high balances"
        print(f"📝 Query: {query}")
        
        # Use the process_query method
        result = await rag_system.process_query(query)
        
        print(f"\n📊 Result:")
        print(f"  Success: {result.get('success', False)}")
        print(f"  Response: {result.get('response', 'No response')[:200]}...")
        print(f"  Confidence: {result.get('confidence', 0.0)}")
        
        if result.get('error'):
            print(f"  Error: {result['error']}")
            
        if result.get('metadata'):
            print(f"  Metadata: {result['metadata']}")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(simple_test())