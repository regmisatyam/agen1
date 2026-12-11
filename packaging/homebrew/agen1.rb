class Agen1 < Formula
  include Language::Python::Virtualenv

  desc "Autonomous research agent: literature, experiments, benchmarks, and a cited paper"
  homepage "https://agen1.satym.me"
  url "https://files.pythonhosted.org/packages/7b/0e/c400de30f6b0e92d8e9d3cc46ca8f08061250a0af9ac4f8b3770fe5512a9/agen1-0.2.0.tar.gz"
  sha256 "29ca674957f0383dc2ef8b232acdc4fd97c123323f4b0387fd0ec7ca86da8b82"
  license "GPL-3.0-only"

  depends_on "python@3.13"

  resource "flit-core" do
    url "https://files.pythonhosted.org/packages/d3/8b/0370578a456986d6995344967a479dd5c9d4e064681550c2a9594bb58b4a/flit_core-4.2.0.tar.gz"
    sha256 "84e4e4d8fdd45ba2613800a3ebc6834de26d47ec9746efc3719f94181137b460"
  end

  resource "setuptools" do
    url "https://files.pythonhosted.org/packages/70/b3/c19426f783614d625699a4b247faf628ea9ab1db228674491767b417f9e1/setuptools-84.2.1.tar.gz"
    sha256 "3ff8b3b5492a0aa66960f4419365a86b84e013070d4313e4d4a6894f5d64d6bc"
  end

  resource "pypdf" do
    url "https://files.pythonhosted.org/packages/1e/e1/ec8f4d155c997c45917153a5521e60d6ee6389d68abdcbc8e44e564caffc/pypdf-6.21.4.tar.gz"
    sha256 "c8817e3f888d47a087872ded69812c1ef30cacb871d6e053e0c00bbaf0bc2163"
  end

  def install
    virtualenv_install_with_resources
  end

  def caveats
    <<~EOS
      Put your model server and keys in ~/.agen1/.env, then run: agen1 doctor
      Long-term memory (mem0) is not included in the Homebrew package.
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/agen1 --version")
  end
end
