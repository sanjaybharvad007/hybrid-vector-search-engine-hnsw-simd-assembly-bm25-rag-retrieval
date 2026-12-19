# NOT BUILT in the environment this project was developed in (no Docker daemon there). See README, "What was not run".
# Stage 1 builds the three native artefacts; stage 2 carries only the server, the two libraries and a bundle.
FROM golang:1.22-bookworm AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ make nasm curl ca-certificates \
    && curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
ENV PATH="/root/.cargo/bin:${PATH}"
WORKDIR /src
COPY Makefile ./
COPY native ./native
COPY lexical ./lexical
COPY server ./server
RUN make build

FROM debian:bookworm-slim
COPY --from=build /src/build/searchd /src/build/libvsearch.so /src/build/liblexical.so /app/
ENV LD_LIBRARY_PATH=/app
VOLUME /bundle
EXPOSE 8080
ENTRYPOINT ["/app/searchd", "-bundle", "/bundle", "-addr", "0.0.0.0:8080"]
