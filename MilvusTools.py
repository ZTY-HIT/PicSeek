from pymilvus import Milvus
from pymilvus import DataType
from pymilvus import MilvusClient
import json

class MilvusTools:

    def __init__(self):
       self.client = Milvus("10.61.1.62", "19530")
       self.client2 = MilvusClient(
        uri="http://10.61.1.62:19530",
       )

    def create_collection(self, collection_name):
        fields = {"fields": [{
                                "name": "id",
                                "type": DataType.INT64,
                                "is_primary": True,
                                "auto_id": True,
                            },
                            {
                                "name": "pcode",
                                "type": DataType.VARCHAR,
                                "params": {"max_length": 64}
                            },
                            {
                                "name": "ocr",
                                "type": DataType.JSON
                            },
                            {
                                "name": "pic_vec",
                                "type": DataType.FLOAT_VECTOR,
                                "params": {"dim": 768}
                            },
                            {
                                "name": "ts",
                                "type": DataType.INT16,
                            }]}

        if collection_name not in self.client.list_collections():
            self.client.create_collection(collection_name=collection_name, fields=fields)
        else:
            print("已存在")

    def insert_data(self, collection_name, inputdata):
        print(inputdata['ocr'])
        res = self.client2.insert(
            collection_name=collection_name,
            data={
                'pcode': inputdata['pcode'],
                'ocr': json.loads(inputdata['ocr']),
                'pic_vec': inputdata['emb'].tolist(),
                'ts': int(inputdata['ts']),
            }
        )
        # entities = [
        #     {"name": "pcode", "type": DataType.VARCHAR, "values": data['pcode']},
        #     {"name": "pic_vec", "type": DataType.FLOAT_VECTOR, "values": [data['emb'].tolist()]},
        #     {"name": "ts", "type": DataType.INT8, "values": int(data['ts'])}
        # ]
        # print(entities)
        # self.client.insert(collection_name, entities)
        # self.client.flush([collection_name])

    def build_index(self, collection_name, field_name):
        index_param = {
            "metric_type": "IP",
            "index_type": "HNSW",
            "params": {"M": 8, "efConstruction": 128}
        }
        self.client.create_index(collection_name, field_name, index_param, timeout=10)
        print("Create index: {}".format(index_param))

    def load(self, collection_name):
        self.client.load_collection(collection_name, timeout=10)
        print("load {} success".format(collection_name))

    def search(self, collection_name, vector_field, search_vectors, mylimit=10):
        search_params = {"metric_type": "IP", "params": {"ef": 1000}}
        results = self.client.search(collection_name, search_vectors, vector_field, param=search_params, limit=mylimit, output_fields=["pcode","ts"])
        print(
            results
        )
        return results[0]
    
    def search_h(self, collection_name, vector_field, search_vectors, mylimit=10 ,fliter=''):
        search_params = {"metric_type": "IP", "params": {"ef": 1000}}
        if fliter:
            expr = fliter
            results = self.client.search(collection_name, search_vectors, vector_field, param=search_params, limit=mylimit, expression=expr, output_fields=["pcode","ts"])
        else:
            results = self.client.search(collection_name, search_vectors, vector_field, param=search_params, limit=mylimit, output_fields=["pcode","ts"])
        print(
            results
        )
        return results[0]