# SCA3D (ICRA 2025): cross-modal 3D shape <-> text retrieval on Text2Shape.
#
# Build:
#   docker build -t osrr/3dagentworld__sca3d:demo .
#
# Data (not bundled, ~1.9 GB from Google Drive, see README):
#   docker/fetch_data.sh <data>      # Parts2Words data + released checkpoint (needs gdown)
#
# Evaluate the released weights on the Text2Shape test split (default command):
#   docker run --rm --gpus all --shm-size=8g -v <data>:/data osrr/3dagentworld__sca3d:demo
#   -> prints S2T/T2S RR@1, RR@5, NDCG@5 and "[demo] RESULT: PASS|FAIL"
#
# Train (reduced schedule via env vars, output under /data/runs/train):
#   docker run --rm --gpus all --shm-size=8g -v <data>:/data \
#     -e NUM_EPOCHS=6 -e STAGE1_EPOCHS=2 -e BATCH_SIZE=128 \
#     osrr/3dagentworld__sca3d:demo docker/run_train.sh
#
# A CUDA GPU is required: the model code calls .cuda() unconditionally.
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

# numpy<2: eval.py uses np.asfarray (removed in NumPy 2).
# protobuf<4: tensorboard_logger ships old generated *_pb2 modules.
RUN pip install --no-cache-dir \
        "numpy<2" "pandas<2.3" "opencv-python-headless<4.11" \
        "protobuf<4" tensorboard_logger==0.1.0 qpth==0.0.18 \
        rich nltk pyyaml gdown

# model.py does "import torchtext" but never uses it; torchtext has no build
# for torch 2.5, so install an empty placeholder package instead.
RUN SP="$(python -c 'import site; print(site.getsitepackages()[0])')" \
    && mkdir -p "$SP/torchtext" \
    && echo '"""Placeholder: SCA3D imports torchtext but does not use it."""' > "$SP/torchtext/__init__.py"

RUN useradd -m -u 1000 sca3d
WORKDIR /opt/SCA3D
COPY --chown=sca3d:sca3d . /opt/SCA3D
RUN chmod +x docker/*.sh

USER sca3d
ENV DATA_DIR=/data
CMD ["docker/run_demo.sh"]
