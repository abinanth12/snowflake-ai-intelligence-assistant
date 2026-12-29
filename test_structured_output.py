
import json

from src.generation.response_schema import (
    build_response_schema,
    parse_response,
    render_answer
)


valid_response = {
    "status": "answered",
    "claims": [
        {
            "text": "Auto-suspend stops inactive warehouses.",
            "source_ids": [1]
        },
        {
            "text": "Warehouse sizing affects credit usage.",
            "source_ids": [2]
        }
    ]
}


invalid_response = {
    "status": "answered",
    "claims": [
        {
            "text": "Auto-suspend stops inactive warehouses.",
            "source_ids": [99]
        }
    ]
}


print("RESPONSE SCHEMA")

print(
    json.dumps(
        build_response_schema(3),
        indent=2
    )
)


print("\nTEST 1: Valid response")

response = parse_response(
    json.dumps(valid_response),
    source_count=3
)

print(render_answer(response))
print("PASS")


print("\nTEST 2: Invalid source ID")

try:

    parse_response(
        json.dumps(invalid_response),
        source_count=3
    )

except ValueError as error:

    print("Invalid citation correctly rejected")
    print(error)
    print("PASS")

else:

    raise AssertionError(
        "Invalid source ID was accepted"
    )


print("\nTEST 3: Insufficient context")

response = parse_response(
    json.dumps({
        "status": "insufficient_context",
        "claims": []
    }),
    source_count=3
)

print(render_answer(response))
print("PASS")
