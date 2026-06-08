import json
import faiss
import numpy as np
import ollama

from web3 import Web3
from sentence_transformers import SentenceTransformer

from config import (
    RPC_URL,
    CONTRACT_ADDRESS,
    MODEL_NAME,
    TOP_K,
    ABI
)

############################################################
# CONNECT TO BLOCKCHAIN
############################################################

web3 = Web3(
    Web3.HTTPProvider(RPC_URL)
)

contract = web3.eth.contract(
    address=Web3.to_checksum_address(CONTRACT_ADDRESS),
    abi=ABI
)

############################################################
# EMBEDDING MODEL
############################################################



embedder = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

############################################################
# EXTRACT VIEW/PURE FUNCTIONS
############################################################

documents = []

for item in ABI:

    if item.get("type") != "function":
        continue

    if item.get("stateMutability") not in ["view", "pure"]:
        continue

    function_name = item["name"]

    inputs = item.get("inputs", [])
    outputs = item.get("outputs", [])

    input_text = "\n".join([
        f"- {inp.get('name', 'param')} ({inp['type']})"
        for inp in inputs
    ])

    output_text = "\n".join([
        f"- {out['type']}"
        for out in outputs
    ])

    chunk = f"""
Function Name: {function_name}

Inputs:
{input_text if input_text else "None"}

Outputs:
{output_text if output_text else "None"}

State Mutability:
{item['stateMutability']}

Signature:
{function_name}(
{', '.join([i['type'] for i in inputs])}
)
"""

    documents.append({
        "text": chunk,
        "metadata": item
    })


############################################################
# BUILD VECTOR DATABASE
############################################################

texts = [doc["text"] for doc in documents]

embeddings = embedder.encode(
    texts,
    convert_to_numpy=True
)

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(
    np.array(embeddings).astype("float32")
)



############################################################
# RETRIEVE TOP FUNCTIONS
############################################################

def retrieve(query, k=TOP_K):

    query_embedding = embedder.encode(
        [query],
        convert_to_numpy=True
    )

    distances, indices = index.search(
        np.array(query_embedding).astype("float32"),
        k
    )

    results = []

    for idx in indices[0]:

        if idx < 0:
            continue

        results.append(documents[idx])

    return results

############################################################
# ASK LLM
############################################################

def choose_function(user_query):

    retrieved_docs = retrieve(user_query)

    context = "\n\n".join(
        [doc["text"] for doc in retrieved_docs]
    )

    prompt = f"""
You are a deterministic smart contract function selection engine.

Your ONLY task is to map a user's request to the most appropriate smart contract function and provide the required arguments.

You are NOT a chatbot.
You are NOT allowed to explain anything.
You are NOT allowed to answer the user's question directly.

==================================================
AVAILABLE FUNCTIONS
==================================================

{context}

==================================================
USER QUERY
==================================================

{user_query}

==================================================
DECISION RULES
==================================================

1. ONLY use functions listed in AVAILABLE FUNCTIONS.

2. NEVER invent a function.

3. NEVER modify a function name.

4. Function names are case-sensitive.

5. Choose EXACTLY ONE function.

6. Return arguments in the EXACT order expected by the selected function.

7. Extract argument values directly from the user's query whenever possible.

8. If a required argument is missing and cannot be confidently inferred, use:
   "UNKNOWN"

9. Prefer semantic meaning over keyword matching.

10. Consider:
    - Function name
    - Input names
    - Input types
    - Output names
    - Output types
    - Description
    - Signature
    - State mutability

11. Never choose a function simply because a word matches.

12. Choose the function whose purpose most closely satisfies the user's intent.

13. If multiple functions appear similar:
    - Prefer the more specific function.
    - Prefer functions requiring fewer assumptions.
    - Prefer exact semantic matches.

14. If no function can reasonably satisfy the request:
    Return:

    {{
        "function": "NO_MATCH",
        "arguments": []
    }}

15. Output MUST be valid JSON.

16. Output MUST contain exactly two keys:
    - function
    - arguments

17. arguments MUST always be an array.

18. Do NOT return comments.

19. Do NOT return markdown.

20. Do NOT return explanations.

21. Do NOT return code blocks.

22. Do NOT return any text before or after the JSON.

23. The response will be parsed automatically by software.
    Any non-JSON output will cause a system failure.

24. Think carefully before selecting a function.

==================================================
VALID RESPONSE EXAMPLES
==================================================

{{
    "function": "balanceOf",
    "arguments": [
        "0x742d35Cc6634C0532925a3b844Bc454e4438f44e"
    ]
}}

{{
    "function": "getProposal",
    "arguments": [15]
}}

{{
    "function": "owner",
    "arguments": []
}}

{{
    "function": "NO_MATCH",
    "arguments": []
}}

==================================================
FINAL TASK
==================================================

Determine the single best function and arguments.

Return ONLY JSON.
"""

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]

############################################################
# PARSE LLM JSON
############################################################

def parse_json(response_text):

    try:
        return json.loads(response_text)

    except:

        start = response_text.find("{")
        end = response_text.rfind("}") + 1

        if start == -1 or end == 0:
            raise Exception(
                "LLM did not return valid JSON"
            )

        cleaned = response_text[start:end]

        return json.loads(cleaned)

############################################################
# EXECUTE SMART CONTRACT CALL
############################################################

def execute_function(function_data):

    function_name = function_data["function"]

    arguments = function_data["arguments"]

    contract_function = getattr(
        contract.functions,
        function_name
    )

    result = contract_function(
        *arguments
    ).call()

    return result

############################################################
# CHAT LOOP
############################################################

print("\nBlockchain Chatbot Started")
print("Type 'exit' to quit\n")

while True:

    query = input("User: ")

    if query.lower() == "exit":
        break

    try:

        llm_output = choose_function(query)

        

        parsed = parse_json(llm_output)

        result = execute_function(parsed)

        print("\nBlockchain Response:")
        print(result)

    except Exception as e:

        print("\nError:")
        print(str(e))