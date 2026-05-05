from neo4j import GraphDatabase

driver = GraphDatabase.driver(
    "bolt://localhost:7687",
    auth=("neo4j", "Ruby@123")
)

with driver.session() as session:
    result = session.run("MATCH (n) RETURN n LIMIT 5")
    print([r.data() for r in result])