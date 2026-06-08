from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDFS

from relagent.MolSubOnto import query_rel_between_indices


def test_query_rel_between_indices_on_template_graph():
    graph = Graph()
    chem = Namespace("http://example.org/chemistry#")
    graph.bind("chem", chem)

    instance_a = URIRef("http://example.org/chemistry#A")
    instance_b = URIRef("http://example.org/chemistry#B")
    relationship = URIRef("http://example.org/chemistry#BondAttachment")

    graph.add((instance_a, chem.indices, Literal("1,2,3")))
    graph.add((instance_b, chem.indices, Literal("4,5")))
    graph.add((relationship, RDFS.label, Literal("BondAttachment")))
    graph.add((instance_a, relationship, instance_b))

    rows = query_rel_between_indices(graph, "1,2,3", "4,5")

    assert len(rows) == 1
    assert str(rows[0]["relationshipLabel"]) == "BondAttachment"
