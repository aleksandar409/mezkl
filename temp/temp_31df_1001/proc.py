import ezkl, asyncio
import os
import json

async def main():
    ezkl.gen_settings("network.onnx")
    res = await ezkl.calibrate_settings("network.onnx", "settings_31df.json", target="resources")
    ezkl.compile_circuit("network.onnx", "network_31df.ezkl", "settings_31df.json")

    ezkl.setup("network_31df.ezkl", "vk_31df.key", "pk_31df.key")
    witness_path = os.path.join('witness_31df.json')
    ezkl.gen_witness()

    proof_path = os.path.join('proof_31df.json')
    ezkl.prove(proof_type="single", proof_path=proof_path)

if __name__ == "__main__":
    asyncio.run(main())