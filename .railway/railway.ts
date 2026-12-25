import { defineRailway, github, postgres, project, service, volume } from "railway/iac";

export default defineRailway(() => {
  const Postgres = postgres("Postgres", { region: "us-west2", volume: { allowOnlineResize: true, region: "us-west2", sizeMB: 5000 } });
  Postgres.deploy = { multiRegionConfig: { "us-west2": { numReplicas: 1 } } };
  Postgres.networking = { privateNetworkEndpoint: "postgres" };
  const omahaVolume = volume("omaha-volume", { alerts: { usage: { "100": {}, "80": {}, "95": {} } }, allowOnlineResize: true, region: "us-west2", sizeMB: 5000 });
  const maxineMachineVolume = volume("maxine-machine-volume", { alerts: { usage: { "100": {}, "80": {}, "95": {} } }, allowOnlineResize: true, region: "us-west2", sizeMB: 5000 });
  const postgresVolume = volume("postgres-volume", { alerts: { usage: { "100": {}, "80": {}, "95": {} } }, allowOnlineResize: true, region: "us-west2", sizeMB: 5000 });
  const baseballBettingVolume = volume("baseball-betting-volume", { alerts: { usage: { "100": {}, "80": {}, "95": {} } }, allowOnlineResize: true, region: "us-west2", sizeMB: 500 });
  const theAlgoVolume = volume("the-algo-volume", { alerts: { usage: { "100": {}, "80": {}, "95": {} } }, allowOnlineResize: true, region: "us-west2", sizeMB: 5000 });
  const maxineMachine = service("maxine-machine", {
    source: github("esusslin/maxine-machine", { branch: "main", checkSuites: false }),
    build: { buildEnvironment: "V3", builder: "nixpacks" },
    healthcheck: "/health",
    healthcheckTimeout: 30,
    replicas: { "us-west2": 1 },
    volumeMounts: { "/data": maxineMachineVolume },
  });
  const baseballBetting = service("baseball-betting", {
    source: github("esusslin/baseball-betting", { branch: "main", checkSuites: false }),
    build: { buildEnvironment: "V3", builder: "nixpacks" },
    healthcheck: "/health",
    healthcheckTimeout: 30,
    replicas: { "us-west2": 1 },
    volumeMounts: { "/data": baseballBettingVolume },
  });
  const theAlgo = service("the-algo", {
    source: github("esusslin/the-algo", { branch: "main", checkSuites: false }),
    build: { buildEnvironment: "V3", builder: "nixpacks" },
    healthcheck: "/health",
    healthcheckTimeout: 30,
    replicas: { "us-west2": 1 },
    volumeMounts: { "/data": theAlgoVolume },
  });
  const omaha = service("omaha", {
    source: github("esusslin/omaha", { branch: "main", checkSuites: false }),
    build: { buildEnvironment: "V3", builder: "nixpacks" },
    healthcheck: "/health",
    healthcheckTimeout: 30,
    replicas: { "us-west2": 1 },
    volumeMounts: { "/data": omahaVolume },
  });

  return project("baseball-betting", {
    variables: { managed: false },
    resources: [maxineMachine, baseballBetting, Postgres, theAlgo, omaha, omahaVolume, maxineMachineVolume, postgresVolume, baseballBettingVolume, theAlgoVolume],
  });
});
